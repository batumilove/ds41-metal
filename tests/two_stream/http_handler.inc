// Force partial writes and a full kernel buffer without a network listener.
static void test_stream_buffer() {
    for (int mode : {0,1,2}) {
        int fds[2], bytes=4096;
        assert(!::socketpair(AF_UNIX,SOCK_STREAM,0,fds));
        assert(!::setsockopt(fds[0],SOL_SOCKET,SO_SNDBUF,&bytes,sizeof(bytes)));
        assert(!::setsockopt(fds[1],SOL_SOCKET,SO_RCVBUF,&bytes,sizeof(bytes)));
        timeval timeout{2,0};
        assert(!::setsockopt(fds[0],SOL_SOCKET,SO_SNDTIMEO,&timeout,sizeof(timeout)));
        assert(!::setsockopt(fds[1],SOL_SOCKET,SO_RCVTIMEO,&timeout,sizeof(timeout)));
        ClientConnection c{fds[0]};
        const int flags=::fcntl(c.fd,F_GETFL);
        assert(flags>=0 && !(flags&O_NONBLOCK));
        std::string first(64*1024,' ');
        for (size_t i=0;i<first.size();++i) first[i]=char(i%251);
        c.stream(first);
        assert(!c.write_failed && !c.pending.empty() && c.pending.size()<first.size());
        assert(::fcntl(c.fd,F_GETFL)&O_NONBLOCK);
        if (mode==0) {
            c.stream("second");
            // No new event during a tool call. The next cancellation
            // checkpoint should still drain part of the pending buffer.
            const auto before=c.pending.size();
            std::string received(first.size()+6-before,'\0');
            assert(::recv(fds[1],received.data(),received.size(),MSG_WAITALL)==ssize_t(received.size()));
            c.blocked_since-=std::chrono::seconds(ClientConnection::send_timeout_s+1);
            assert(!c.cancelled() && c.pending.size()==before);
            assert(!c.stream_cancelled() && c.pending.size()<before);
            std::thread reader([&] {
                char buf[2003];
                ssize_t n;
                while ((n=::recv(fds[1],buf,sizeof(buf),0))>0) received.append(buf,n);
                assert(n==0);
            });
            assert(c.send("final") && c.pending.empty() && ::fcntl(c.fd,F_GETFL)==flags);
            assert(c.blocked_since==ClientConnection::Clock::time_point{});
            // Match the handler's terminal close. A half-close can leave
            // recv waiting for EOF on Darwin after the last byte arrived.
            assert(!::close(fds[0]));
            reader.join();
            assert(received==first+"secondfinal");
        } else {
            if (mode==1) {
                c.stream(std::string(ClientConnection::max_pending,'x'));
            } else {
                // Simulate no progress for a full send timeout.
                c.blocked_since-=std::chrono::seconds(ClientConnection::send_timeout_s+1);
                assert(c.stream_cancelled());
            }
            assert(c.pending.size()<=ClientConnection::max_pending);
            assert(c.cancelled() && c.write_failed && !c.send("final"));
            ::close(fds[0]);
        }
        ::close(fds[1]);
    }
    std::puts("Stream partial writes, ordering, descriptor flags, cap and timeout passed");
}

// Feed the real HTTP handler through private socket pairs. The fixture
// expands each synthetic tool schema into a distinct long token history.
struct TestTokenizer : ds41::BPETokenizer {
    Tokens encode_chat_v41(const std::vector<ds41::ChatMessage>&,
                           const std::vector<std::string>& schemas, bool, int,
                           std::string (*)(const std::string&)) const {
        assert(schemas.size()==1);
        int lane=schemas.front().find(tool[1])!=std::string::npos;
        assert(schemas.front().find(tool[lane])!=std::string::npos);
        return Tokens(prompt_len[lane],'A'+lane);
    }
};

static std::string read_response(int fd) {
    std::string out;
    char buf[8192];
    ssize_t n;
    while ((n=::recv(fd,buf,sizeof(buf),0))>0) out.append(buf,n);
    assert(n==0);
    ::close(fd);
    return out;
}

enum class Cutoff { Output, EarlyOutput, Sequence };

// A valid proposal in reasoning is followed by a different, truncated
// answer. Neither the wire format nor a Responses continuation may act on it.
static void test_truncated_tool(const ds41::BPETokenizer& base, bool responses, bool stream, Cutoff cutoff) {
    Scripted eng(false);
    auto& cfg=eng.cfg;
    TestTokenizer tok{base};
    const bool use_mtp=true, pair_enabled=false;
    const std::string api_key;
    const std::vector<std::string> model_aliases;
    Gate infer_gate;
    DualPairCoordinator dual_coordinator;
    #include "client-handler.inc"

    const std::string old_call=R"(<|DSML| calls><|DSML| invoke name="lookup_alpha"></|DSML| invoke></|DSML| calls>)";
    auto& script=eng.script[0];
    script.assign(old_call.begin(),old_call.end());
    script.push_back(end_thought);
    const bool guard=cutoff==Cutoff::Sequence;
    const bool early=cutoff!=Cutoff::Output;
    const std::string answer=early ? "Answer <|D" : "Answer <|DSML";
    script.insert(script.end(),answer.begin(),answer.end());
    // The first token is emitted before advancing the sequence position.
    if (guard) cfg.max_seq_len=prompt_len[0]+script.size()-1+sequence_margin;
    const auto cap=std::to_string(script.size()+(guard ? 2 : 0));
    script.push_back(early ? 'S' : '|');
    const auto next_id=g_call_counter.load();
    std::string body=responses ? R"({"input":"test","max_output_tokens":)" :
        R"({"messages":[{"role":"user","content":"test"}],"max_tokens":)";
    body+=cap+R"(,"temperature":0,"stream":)"+(stream ? "true" : "false")+
        R"(,"tools":[{"type":"function","function":{"name":"lookup_alpha","parameters":{"type":"object"}}}]})";
    const std::string path=responses ? "/v1/responses" : "/v1/chat/completions";
    int fd[2];
    assert(!::socketpair(AF_UNIX,SOCK_STREAM,0,fd));
    std::thread handler(handle_client,fd[0]);
    assert(send_all(fd[1],"POST "+path+" HTTP/1.1\r\nContent-Length: "+std::to_string(body.size())+"\r\n\r\n"+body));
    const auto reply=read_response(fd[1]);
    handler.join();
    auto has=[&](const std::string& field) { return reply.find(field)!=std::string::npos; };
    assert(reply.starts_with(guard && !stream ? "HTTP/1.1 502 Bad Gateway\r\n" : "HTTP/1.1 200 OK\r\n"));
    assert(g_call_counter.load()==next_id && !has("\"tool_calls\"") && !has("\"function_call\""));
    assert(!has("response.function_call_arguments.") && has("\"error\"")==guard);
    if (guard) {
        assert(has("\"code\":\"inference_tool_protocol_error\"") && resp_store.empty());
        if (responses) {
            assert(has("\"status\":\"failed\"") && has("\"output\":[]"));
            assert(has("event: response.failed\n")==stream && !has("event: response.completed\n"));
        } else {
            assert(has("data: [DONE]")==stream && !has("\"finish_reason\":\"tool_calls\""));
        }
    } else if (responses) {
        assert(has("\"status\":\"incomplete\"") && has("\"output_tokens\":"+cap+","));
        assert(has("event: response.incomplete\n")==stream && !has("event: response.completed\n"));
        assert(resp_store.size()==1 && !resp_store.back().messages.empty());
        const auto& last=resp_store.back().messages.back();
        assert(last.role=="assistant" && last.content==(early ? answer : "Answer ") && last.tool_calls.empty() &&
               last.reasoning_content.empty());
    } else {
        assert(has("\"finish_reason\":\"length\"") && has("\"completion_tokens\":"+cap+","));
        assert(has("data: [DONE]")==stream);
    }
    auto state=infer_gate.status();
    assert(state.finished==unsigned(!guard) && state.errors==unsigned(guard) && !state.cancelled && !state.finishing &&
           !state.active && !state.queued && !state.paused);
    // Preserve prefix reuse without seeding later proposals from a rejected call.
    assert(!eng.kv_snapshots.empty());
    for (const auto& snap : eng.kv_snapshots)
        assert(snap.tokens.size()<prompt_len[0] && !snap.transitions);
}

using SsePrefixes = std::array<std::string,2>;
static SsePrefixes test_http(const ds41::BPETokenizer& base, bool enable, bool both_stream,
                             int half_close=-1, bool fail=false, int slow=-1, bool drop=false) {
    Scripted eng(true);
    eng.fail_batch=fail;
    const auto streaming=[&](int i) { return both_stream || i==0; };
    const int cancelled=drop ? slow : (half_close>=0 && streaming(half_close) ? half_close : -1);
    auto& cfg=eng.cfg;
    TestTokenizer tok{base};
    const bool use_mtp=true;
    const std::string api_key;
    const std::vector<std::string> model_aliases;
    Gate infer_gate;
    DualPairCoordinator dual_coordinator;
    assert(!dual_scheduler_enabled(eng,true));
    eng.second_topk=eng.second_rows=eng.b_active_map; // Only presence is inspected.
    cfg.yield_prefill=false;
    assert(!dual_scheduler_enabled(eng,true));
    cfg.yield_prefill=true;
    assert(!dual_scheduler_enabled(eng,false));
    cfg.dual_decode=enable;
    const bool pair_enabled=dual_scheduler_enabled(eng,use_mtp);
    assert(pair_enabled==enable);
    #include "client-handler.inc"

    auto contains=[](const std::string& s, const std::string& sub) { return s.find(sub)!=std::string::npos; };
    // Hold admission until both handlers are queued, without sleeps.
    assert(infer_gate.try_lock());
    std::thread handlers[2], readers[2];
    SsePrefixes responses;
    int delayed_fd=-1;
    for (int i : {0,1}) {
        int fd[2];
        assert(!::socketpair(AF_UNIX,SOCK_STREAM,0,fd));
        if (i==half_close) eng.half_close_fd=fd[1];
        if (i==slow) {
            assert(enable && both_stream && !fail && half_close<0);
            int bytes=4096;
            assert(!::setsockopt(fd[0],SOL_SOCKET,SO_SNDBUF,&bytes,sizeof(bytes)));
            assert(!::setsockopt(fd[1],SOL_SOCKET,SO_RCVBUF,&bytes,sizeof(bytes)));
            delayed_fd=fd[1];
        }
        handlers[i]=std::thread(handle_client,fd[0]);
        auto body=request_body(i,streaming(i));
        assert(send_all(fd[1],"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: "+
                        std::to_string(body.size())+"\r\n\r\n"+body));
        if (i!=slow) readers[i]=std::thread([&,i,client=fd[1]] { responses[i]=read_response(client); });
        auto deadline=Gate::Clock::now()+3s;
        while (infer_gate.status().queued!=unsigned(i+1)) {
            assert(Gate::Clock::now()<deadline);
            std::this_thread::yield();
        }
    }
    const auto start=Gate::Clock::now();
    infer_gate.unlock();
    if (slow>=0) {
        // Do not drain even one byte until the other request has completed.
        // Both engine lanes must be free before the socket timeout.
        for (;;) {
            auto st=infer_gate.status();
            // Withholding the reader until its peer succeeds proves the
            // ordering without a throughput requirement on sanitizer builds.
            assert(!st.cancelled && !st.errors && st.finished<2);
            if (st.finished==1 && st.finishing==1 && !st.active && !st.paused) break;
            std::this_thread::sleep_for(1ms);
        }
        assert(infer_gate.try_lock());
        infer_gate.unlock();
        std::printf("Delayed reader %d drop=%d peer complete in %.3f s\n",
                    slow,int(drop),Gate::seconds(Gate::Clock::now()-start));
        if (drop) ::close(delayed_fd);
        else responses[slow]=read_response(delayed_fd);
    }
    for (int i : {0,1}) {
        handlers[i].join();
        if (i!=slow) readers[i].join();
        if (drop && i==slow) continue;
        const auto& r=responses[i];
        assert(r.starts_with(fail && !streaming(i) ? "HTTP/1.1 502 " : "HTTP/1.1 200 OK\r\n"));
        assert(contains(r,"data: [DONE]")==(streaming(i) && i!=cancelled));
        assert(contains(r,"\"code\":\"paired_verification_failed\"")==fail);
        if (fail || i==cancelled) {
            assert(!contains(r,"\"tool_calls\"") && !contains(r,"\"usage\""));
            continue;
        }
        assert(contains(r,tool[i]) && contains(r,value[i]) && !contains(r,tool[1-i]) &&
               !contains(r,value[1-i]) && contains(r,"\"finish_reason\":\"tool_calls\""));
        if (streaming(i)) {
            // Compare every seeded delta, excluding generated tool IDs
            // and timing fields, which vary between identical requests.
            auto end=r.find("\"tool_calls\":[");
            assert(end!=std::string::npos && contains(r,"\"reasoning_content\""));
            responses[i].resize(end);
        }
    }
    const auto paired=dual_coordinator.paired_count();
    assert(!dual_coordinator.waiting() && eng.batches==paired+unsigned(fail));
    assert(enable ? eng.batches>2 : !eng.batches);
    if (fail || (cancelled>=0 && !drop)) assert(eng.batches==3);
    if (half_close>=0 && cancelled<0) assert(eng.batches>3);
    int fd[2];
    assert(!::socketpair(AF_UNIX,SOCK_STREAM,0,fd));
    assert(send_all(fd[1],"GET /v1/capacity HTTP/1.1\r\n\r\n"));
    handle_client(fd[0]);
    auto status=read_response(fd[1]);
    assert(status.starts_with("HTTP/1.1 200 OK\r\n"));
    assert(contains(status,"\"dual_paired\":"+std::to_string(paired)+","));
    assert(contains(status,"\"active\":0,\"paused\":0,\"queued\":0,"));
    assert(contains(status,"\"finishing\":0,"));
    const int errors=fail ? 2 : 0, cancellations=cancelled>=0;
    assert(contains(status,"\"completed\":"+std::to_string(2-errors-cancellations)+","));
    assert(contains(status,"\"errors\":"+std::to_string(errors)+","));
    assert(contains(status,"\"cancelled\":"+std::to_string(cancellations)+","));
    std::printf("HTTP pair enabled=%d streams=%d batches=%u half_close=%d cancelled=%d errors=%d\n",
                int(enable),1+int(both_stream),eng.batches,half_close,cancellations,errors);
    return responses;
}
