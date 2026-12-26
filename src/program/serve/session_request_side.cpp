// src/program/serve/session_request_side.cpp - a side reading (fresh=N): the ids behind side_at read and answered as a
// conversation of their own, on the rows after the conversation's, and the way back to it.
#include "session_runtime.hpp"

namespace basalt::program::serve {

// The session stands at side_at. Nothing is switched before the checkpoint that leads back is there.
Flow SessionRequest::side_begin() {
    if (const Flow flow = prompt_end(); flow != Flow::proceed) return flow;
    if (!rt_.checkpoint_at(side_at, ConvCheckpoint::kTurnEnd, ids)) {
        std::printf("ERR saving a conversation checkpoint failed: %s\n", runtime_.err.c_str());
        return Flow::error;
    }
    runtime_.ckd_finish();   // a save that failed has left the chain
    std::vector<ConvCheckpoint>& checks = runtime_.checks;
    const auto at_side = std::find_if(checks.begin(), checks.end(), [&](const ConvCheckpoint& c) { return (int64_t) c.ids.size() == side_at; });
    if (at_side == checks.end()) {   // the session still stands at side_at, with its conversation
        runtime_.live.assign(ids32.begin(), ids32.begin() + side_at);
        runtime_.live_imgs = runtime_.imgs_below(runtime_.req_imgs, side_at);
        runtime_.live_ok = true;
        std::printf("ERR fresh: no checkpoint could be taken at token %lld\n", (long long) side_at);
        return Flow::next;
    }
    mark_turn_anchor(checks, side_at);
    side_check_ = std::move(*at_side);
    checks.erase(at_side);
    side_on = true;   // from here side_end leads back
    if (const basalt::model::Result r = rt_.fresh_on(side_at); !r.ok()) {
        std::printf("ERR fresh: %s\n", r.message.c_str());
        return Flow::next;
    }
    basalt::log::info("basalt serve", "side reading: %lld tokens beside a conversation of %lld", (long long) (n - side_at),
                      (long long) side_at);
    return Flow::proceed;
}

void SessionRequest::side_end() {
    if (!side_on) return;
    side_on = false;
    bool back = false;
    try {
        back = side_back();
    } catch (const std::exception& e) {
        runtime_.err = e.what();
    }
    if (back) return;
    basalt::log::warn("basalt serve", "the way back from a side reading failed (%s); the conversation is read again when it returns",
                      runtime_.err.c_str());
    runtime_.err.clear();
    runtime_.live.clear();
    runtime_.live_imgs.clear();
    runtime_.live_ok = false;
    runtime_.checks.clear();
}

bool SessionRequest::side_back() {
    if (basalt::core::gpu_left_running().load()) {   // a copy would wait for the stuck window
        runtime_.err = "the GPU did not finish a window";
        return false;
    }
    rt_.session().end_prompt();   // a read that failed may have left it open
    if (!checkpoint_mount(side_check_)) return false;
    runtime_.live = side_check_.ids;
    runtime_.live_imgs = side_check_.imgs;
    runtime_.checks.push_back(std::move(side_check_));
    runtime_.live_ok = true;
    return true;
}

}  // namespace basalt::program::serve
