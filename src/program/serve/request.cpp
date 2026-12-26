// src/program/serve/request.cpp - ordered execution of one request.
#include "request.hpp"

namespace basalt::program::serve {

Flow Request::execute() {
    if (basalt::core::diagnostics().decode_timing) first_token_timing.emplace(Clock::now());
    struct Scope {   // what tells the idle conversations' parking where this request works, until it ends
        Request& q;
        ~Scope() {
            q.side_end();   // (an exception's way out: every other has been through finish_request)
            Runtime& r = q.runtime_;
            r.solo_out = nullptr; r.solo_busy = false; r.park_keep = -1;
        }
    } scope{*this};
    auto finish_request = [&](Flow flow) -> Flow {
        side_end();   // before the slots that hold nothing give their cells back
        if (flow == Flow::next) {
            runtime_.admit_slot = -1;
            if (!leave_in_slot()) {
                std::printf("ERR %s\n", runtime_.err.c_str());
                std::fflush(stdout);
                return Flow::error;
            }
            runtime_.release_unheld_slots();   // what the request's slot no longer keeps goes back to the KV pool
            std::fflush(stdout);
        } else if (flow == Flow::error) {
            std::fflush(stdout);
        }
        return flow;
    };
    if (const Flow flow = parse(); flow != Flow::proceed) return finish_request(flow);
    if (const Flow flow = prepare_prompt(); flow != Flow::proceed) return finish_request(flow);
    if (const Flow flow = restore(); flow != Flow::proceed) return finish_request(flow);
    if (const Flow flow = read_prompt(); flow != Flow::proceed) return finish_request(flow);
    if (const Flow flow = decode(); flow != Flow::proceed) return finish_request(flow);
    return finish_request(complete());
}

}  // namespace basalt::program::serve
