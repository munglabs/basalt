// src/models/qwen4exp/serve/qfn_image.cpp - a request's image positions and the quality gate's chunk.
#include "basalt/core/device_copy.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "qfn_request.hpp"
#include "basalt/vision/mrope_positions.hpp"

namespace basalt::models::qwen4exp::serve {

bool QfnRequest::parse_begin() { return !runtime_.mtp_on || runtime_.mtp.use_main(runtime_.err); }
float QfnRequest::default_relax() const { return runtime_.o.relaxed_drafting; }

Flow QfnRequest::prepare_image() {
    if (const Flow flow = begin_quality_gate(runtime_.ppl_base, runtime_.ppl_out, runtime_.S); flow != Flow::proceed) return flow;
    if (!(geni || !runtime_.mrope_identity)) runtime_.sp.embd_rows = nullptr;
    if (geni || !runtime_.mrope_identity) {
        if (runtime_.batch_on()) {
            if (runtime_.admit_slot >= 0) {
                basalt::log::info("basalt serve",
                                  "M-RoPE: slot %d waits for active batch slots to finish before switching image table",
                                  runtime_.admit_slot);
                std::printf("BWAIT %d\n", runtime_.admit_slot);
                std::fflush(stdout);
                runtime_.admit_slot = -1;
                runtime_.admit_hold = false;
                return Flow::next;
            }
            std::printf("ERR cannot switch image M-RoPE table while another batch slot is actively decoding\n");
            std::fflush(stdout);
            return Flow::next;
        }
        runtime_.sp.embd_rows = nullptr;
        runtime_.split_mrope_ready = false;
        // Request rows and the upload source may be reused only after all prior consumers finish.
        auto quiet = [](int dev) {
            const basalt::core::OnDevice on(dev);
            return cudaDeviceSynchronize() == cudaSuccess;
        };
        bool settled = quiet(0);
        for (const auto& st : runtime_.stages) settled = quiet(st->dev) && settled;
        for (const auto& st : runtime_.pstages) settled = quiet(st->dev) && settled;
        if (!settled) {
            std::printf("ERR settling previous image work failed\n");
            std::fflush(stdout);
            return Flow::error;
        }
        // positions for every cell this request can reach; the identity again for a text request
        std::string ve;
        const int64_t cells = (int64_t) runtime_.mrope_host.size() / 3;
        if (n < 0 || n > cells || n > runtime_.o.max_context) {
            std::printf("ERR prompt exceeds the image position table or context\n");
            std::fflush(stdout);
            return Flow::next;
        }
        runtime_.row_ptr.assign((size_t) n, nullptr);
        auto put = [&](int64_t c, int64_t t, int64_t h, int64_t w) {
            runtime_.mrope_host[(size_t) c * 3] = (int32_t) t;
            runtime_.mrope_host[(size_t) c * 3 + 1] = (int32_t) h;
            runtime_.mrope_host[(size_t) c * 3 + 2] = (int32_t) w;
        };
        if (!geni) {
            for (int64_t c = 0; c < cells; ++c) put(c, c, c, c);
        } else {
            struct Img { int64_t n, nx, ny; size_t off; };
            std::vector<Img> imgs;
            runtime_.img_rows.clear();
            std::FILE* f = std::fopen(emb_path.c_str(), "rb");
            if (!f) ve = "cannot open " + emb_path;
            while (f && ve.empty()) {
                int32_t hdr[5];
                const size_t got = std::fread(hdr, 1, sizeof hdr, f);
                if (got == 0) {
                    if (std::ferror(f)) ve = "cannot read embeddings file";
                    break;
                }
                if (got != sizeof hdr || hdr[0] != 0x31455653 || hdr[1] < 1 || hdr[2] < 1 || hdr[3] < 1 ||
                    (int64_t) hdr[2] * hdr[3] != hdr[1] || hdr[4] != (int32_t) runtime_.g.n_embd ||
                    hdr[1] > n || runtime_.img_rows.size() / (size_t) hdr[4] > (size_t) (n - hdr[1])) {
                    ve = "bad embeddings file (expected basalt-vision records of width " +
                         std::to_string((long long) runtime_.g.n_embd) + ")";
                    break;
                }
                const size_t off = runtime_.img_rows.size(), cnt = (size_t) hdr[1] * (size_t) hdr[4];
                runtime_.img_rows.resize(off + cnt);
                if (std::fread(runtime_.img_rows.data() + off, sizeof(float), cnt, f) != cnt) { ve = "short embeddings file"; break; }
                imgs.push_back({hdr[1], hdr[2], hdr[3], off});
            }
            if (f) std::fclose(f);
            // each run of a picture's pad or a video group's takes the next record, in order
            std::vector<int64_t> pads = {runtime_.o.image_pad_id}, runs;
            if (runtime_.o.video_pad_id >= 0) pads.push_back(runtime_.o.video_pad_id);
            std::vector<basalt::vision::MediaGrid> grids;
            for (const Img& im : imgs) grids.push_back({im.n, im.nx, im.ny});
            if (ve.empty()) ve = basalt::vision::mrope_positions(ids.data(), n, pads, grids, cells, runtime_.mrope_host.data(), runs);
            for (size_t k = 0; ve.empty() && k < runs.size(); ++k) {
                const Img& im = imgs[k];
                const int64_t i = runs[k];
                {   // what the conversation cache compares: a picture is its pad, its grid and its embeddings
                    const int64_t grid[4] = {ids[(size_t) i], im.n, im.nx, im.ny};
                    uint64_t h = fnv1a(grid, sizeof grid);
                    h = fnv1a(runtime_.img_rows.data() + im.off, (size_t) im.n * (size_t) runtime_.g.n_embd * sizeof(float), h);
                    runtime_.req_imgs.push_back({i, h});
                }
                for (int64_t j = 0; j < im.n; ++j)
                    runtime_.row_ptr[(size_t) (i + j)] = runtime_.img_rows.data() + im.off + (size_t) j * (size_t) runtime_.g.n_embd;
            }
        }
        // Wait on both sides of the copy: prior consumers are done and non-blocking stage streams
        // cannot race a pageable upload. The address stays registered for the stage's lifetime.
        auto upload = [&](int dev, int32_t* dst) {
            const basalt::core::OnDevice on(dev);
            return dst != nullptr && cudaDeviceSynchronize() == cudaSuccess &&
                   basalt::core::device_copy(dst, runtime_.mrope_host.data(),
                                             runtime_.mrope_host.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess &&
                   cudaDeviceSynchronize() == cudaSuccess;
        };
        auto upload_main = [&]() {
            bool ok = upload(0, runtime_.d_mrope);
            for (auto& st : runtime_.stages) {
                const bool landed = upload(st->dev, st->mrope);
                ok = landed && ok;
            }
            return ok;
        };
        auto upload_peers = [&]() {
            if (!runtime_.split_ready) return true;
            bool ok = true;
            bool quiet = true;
            for (auto& st : runtime_.pstages) {
                const bool landed = st->mrope_cells == cells && upload(st->dev, st->mrope);
                ok = landed && ok;
                if (!landed) {
                    const basalt::core::OnDevice on(st->dev);
                    const bool settled = cudaDeviceSynchronize() == cudaSuccess;
                    quiet = settled && quiet;
                }
            }
            runtime_.split_mrope_ready = ok;
            if (!ok) {
                // No layer has run. Keep the main path available, but never launch stale peer tables.
                runtime_.split_ready = false;
                basalt::log::warn("basalt serve", "prompt split: off (the image position upload failed)");
            }
            return quiet;
        };
        if (ve.empty() && !upload_main()) ve = "the image position upload failed";
        if (!ve.empty()) {
            for (int64_t c = 0; c < cells; ++c) put(c, c, c, c);
            const bool restored = upload_main();
            const bool peers_quiet = upload_peers();
            runtime_.mrope_identity = restored;
            runtime_.row_ptr.clear();
            runtime_.img_rows.clear();
            runtime_.req_imgs.clear();
            std::printf("ERR %s%s\n", ve.c_str(), restored ? "" : "; restoring image positions failed");
            std::fflush(stdout);
            // Failed recovery leaves device state unknown; the serving loop must stop.
            return restored && peers_quiet ? Flow::next : Flow::error;
        }
        if (!upload_peers()) {
            std::printf("ERR settling peer image positions failed\n");
            std::fflush(stdout);
            return Flow::error;
        }
        runtime_.mrope_identity = !geni;
    }
    runtime_.sp.embd_rows = geni ? runtime_.row_ptr.data() : nullptr;
    return Flow::proceed;
}

}  // namespace basalt::models::qwen4exp::serve