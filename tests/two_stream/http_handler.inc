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

static void test_http(const ds41::BPETokenizer& base, bool enable, bool both_stream,
                      int half_close=-1, bool fail=false) {
    Scripted eng(true);
    eng.fail_batch=fail;
    const auto streaming=[&](int i) { return both_stream || i==0; };
    const int cancelled=half_close>=0 && streaming(half_close) ? half_close : -1;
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

    auto read_response=[](int fd) {
        std::string out;
        char buf[8192];
        ssize_t n;
        while ((n=::recv(fd,buf,sizeof(buf),0))>0) out.append(buf,n);
        assert(n==0);
        ::close(fd);
        return out;
    };
    auto contains=[](const std::string& s, const std::string& sub) { return s.find(sub)!=std::string::npos; };
    // Hold admission until both handlers are queued, without sleeps.
    assert(infer_gate.try_lock());
    std::thread handlers[2], readers[2];
    std::string responses[2];
    for (int i : {0,1}) {
        int fd[2];
        assert(!::socketpair(AF_UNIX,SOCK_STREAM,0,fd));
        if (i==half_close) eng.half_close_fd=fd[1];
        handlers[i]=std::thread(handle_client,fd[0]);
        auto body=request_body(i,streaming(i));
        assert(send_all(fd[1],"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: "+
                        std::to_string(body.size())+"\r\n\r\n"+body));
        readers[i]=std::thread([&,i,client=fd[1]] { responses[i]=read_response(client); });
        auto deadline=Gate::Clock::now()+3s;
        while (infer_gate.status().queued!=unsigned(i+1)) {
            assert(Gate::Clock::now()<deadline);
            std::this_thread::yield();
        }
    }
    infer_gate.unlock();
    for (int i : {0,1}) {
        handlers[i].join();
        readers[i].join();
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
    }
    const auto paired=dual_coordinator.paired_count();
    assert(!dual_coordinator.waiting() && eng.batches==paired+unsigned(fail));
    assert(enable ? eng.batches>2 : !eng.batches);
    if (fail || cancelled>=0) assert(eng.batches==3);
    if (half_close>=0 && cancelled<0) assert(eng.batches>3);
    int fd[2];
    assert(!::socketpair(AF_UNIX,SOCK_STREAM,0,fd));
    assert(send_all(fd[1],"GET /v1/capacity HTTP/1.1\r\n\r\n"));
    handle_client(fd[0]);
    auto status=read_response(fd[1]);
    assert(status.starts_with("HTTP/1.1 200 OK\r\n"));
    assert(contains(status,"\"dual_paired\":"+std::to_string(paired)+","));
    assert(contains(status,"\"active\":0,\"paused\":0,\"queued\":0,"));
    const int errors=fail ? 2 : 0, cancellations=cancelled>=0;
    assert(contains(status,"\"completed\":"+std::to_string(2-errors-cancellations)+","));
    assert(contains(status,"\"errors\":"+std::to_string(errors)+","));
    assert(contains(status,"\"cancelled\":"+std::to_string(cancellations)+","));
    std::printf("HTTP pair enabled=%d streams=%d batches=%u half_close=%d cancelled=%d errors=%d\n",
                int(enable),1+int(both_stream),eng.batches,half_close,cancellations,errors);
}
