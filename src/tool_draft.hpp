#pragma once
// Proposals for the verifier only. No text, function or argument is sent
// to the caller until a normal target forward pass has selected every token.
#include <cctype>
#include <algorithm>

struct ToolDraft {
    using Ids = std::vector<int32_t>;
    Ids call, closing, fields;
    bool complete = false;
    int32_t think_end = -1;
    static std::string lower(std::string s) {
        for(char& c : s) if (c >= 'A' && c <= 'Z') c += 32;
        return s;
    }
    static bool simple_name(const std::string& s) {
        return !s.empty() && s.size() <= 128 && s.find_first_of("<>\n\r\"") == std::string::npos;
    }
    // A unique literal is an inexpensive candidate for a single parameter.
    static std::string literal(const std::string& text, const std::string& type) {
        std::string found;
        if (type == "integer" || type == "number") {
            for (size_t i = 0; i < text.size(); ++i) {
                if (!std::isdigit((unsigned char)text[i])) continue;
                size_t begin = i;
                while (i+1 < text.size() && std::isdigit((unsigned char)text[i+1])) ++i;
                if (begin && text[begin-1] == '-') --begin;
                auto n = text.substr(begin, i+1-begin);
                if (n.size()>20 || (!found.empty() && n!=found)) return {};
                found=n;
            }
        } else if (type == "string") {
            for(char quote : {'"', '\'', '`'}) {
                auto start=text.find(quote);
                if (start==std::string::npos) continue;
                auto end=text.find(quote,start+1);
                if(end!=std::string::npos && end-start<128 && text.find(quote,end+1)==std::string::npos)
                    return text.substr(start+1,end-start-1);
            }
            // A short title-cased name at the end of a sentence.
            auto end=text.find_last_not_of(" \t\r\n.?!,");
            if (end==std::string::npos) return {};
            auto b=text.find_last_of(" \t\r\n", end);
            if (b==std::string::npos || end-b>48 || !std::isupper((unsigned char)text[b+1])) return {};
            for (size_t j=b+1;j<=end;++j) if(!std::isalpha((unsigned char)text[j]))return {};
            found=text.substr(b+1,end-b);
        }
        return found;
    }

    ToolDraft(const ds41::BPETokenizer& tok, const ChatReq* req, bool enabled) {
        if (!req || !enabled || req->messages.empty()) return;
        think_end=tok.think_end_id;
        const auto& last=req->messages.back();
        if (last.role!="tool" && req->tool_schemas_json.empty()) return;
        std::string_view user;
        for(auto it=req->messages.rbegin();it!=req->messages.rend();++it) if (it->role=="user") {user=it->content;break;}
        if (user.size()>8192) user.remove_prefix(user.size()-8192);
        const std::string text(user);
        if (last.role=="tool" && last.content.size()<=8192) {
            JsonVal result;
            JsonParser p{last.content,0};
            if(!p.parse_val(result)||result.type!=JsonVal::JOBJ||result.obj.size()>32) return;
            const auto q=lower(text);
            std::vector<std::pair<size_t,std::string>> matches;
            for(const auto& item:result.obj) {
                const auto& name=item.first;const auto& v=item.second;
                if(!simple_name(name) || name.size()<2 || (v.type!=JsonVal::JSTR && v.type!=JsonVal::JNUM)) continue;
                auto start=q.find(lower(name));
                if (start==std::string::npos || (start && std::isalnum((unsigned char)q[start-1]))) continue;
                std::string value=v.type==JsonVal::JSTR?v.str:v.dump();
                if (!value.empty() && value.size()<=128) matches.emplace_back(start,value);
            }
            if (matches.empty()||matches.size()>5) return;
            std::sort(matches.begin(),matches.end());
            std::string candidate;
            for(const auto& item:matches) {
                if (!candidate.empty()) candidate+=' ';
                candidate+=item.second;
            }
            fields=tok.encode(candidate);
            return;
        }
        if(last.role!="user" || req->tool_names.empty() || req->tool_names.size()>128 ||
           req->tool_schemas_json.size()!=req->tool_names.size())return;
        size_t idx=0;
        if(req->tool_names.size()>1) {
            idx=SIZE_MAX;
            for(size_t j=0;j<req->tool_names.size();++j) if(text.find(req->tool_names[j])!=std::string::npos) {
                if(idx!=SIZE_MAX)return;
                idx=j;
            }
            if(idx==SIZE_MAX)return;
        }
        const auto& name=req->tool_names[idx];
        const auto& raw=req->tool_schemas_json[idx];
        if(!simple_name(name)||raw.size()>32768)return;
        JsonVal schema;
        JsonParser p{raw,0};
        if(!p.parse_val(schema))return;
        std::string proposal="\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\""+name+"\">\n";
        const auto* params=schema.get("parameters");
        const auto* props=params?params->get("properties"):nullptr;
        const std::string end="</｜DSML｜ invoke>\n</｜DSML｜ calls>";
        if(props && props->type==JsonVal::JOBJ && props->obj.size()==1) {
            const auto& key=props->obj[0].first;
            const auto* type=props->obj[0].second.get("type");
            if(!simple_name(key)||!type)return;
            auto value=literal(text,type->str_or());
            proposal+="<｜DSML｜ parameter name=\""+key+"\" string=\""+(type->str_or()=="string"?"true":"false")+"\">";
            auto close="</｜DSML｜ parameter>\n"+end;
            closing=tok.encode(close);
            if (!value.empty()) {proposal+=value+close;complete=true;}
        } else if (!props || props->obj.empty()) {proposal+=end;complete=true;}
        call=tok.encode(proposal);
    }

    int propose(const Ids& output, bool thinking, bool dsml, int limit, int32_t* dst) const {
        if(limit<2 || output.empty())return 0;
        auto take=[&](const Ids& seq,size_t offset,bool final) -> int {
            if(offset>=seq.size())return 0;
            int left=int(seq.size()-offset);
            int n=std::min(limit,left);
            if (final && left>limit && limit==11) {
                const int steps=(left+12)/12;
                n=std::min(n,(left+steps)/steps-1);
            }
            if(n<2) return 0;
            std::copy_n(seq.data()+offset,n,dst);
            return n;
        };
        if(thinking){
            // Inside reasoning, let the target verify a copied literal from
            // the current tool response after enough distinctive context.
            if(fields.size()>=5 && output.size()>=3){
                size_t best=2,offset=0;
                for(size_t j=3;j+2<=fields.size();j++){
                    size_t n=0;
                    while(n<j && n<output.size() && output[output.size()-n-1]==fields[j-n-1])n++;
                    if(n>best){best=n;offset=j;}
                }
                if(offset)return take(fields,offset,false);
            }
            return 0;
        }
        if(!fields.empty()){
            size_t start=output.size();
            while(start && output[start-1]!=think_end && output.size()-start<=fields.size())--start;
            size_t len=output.size()-start;
            if (len<=fields.size() && std::equal(output.begin()+start,output.end(),fields.begin()))return take(fields,len,false);
        }
        if(call.empty())return 0;
        size_t i=output.size();
        while(i>0 && output[i-1]!=think_end && output.size()-i<=call.size())--i;
        size_t done=output.size()-i;
        if(done>0 && done<call.size() && std::equal(output.begin()+i,output.end(),call.begin()))return take(call,done,complete);
        if(dsml && !closing.empty()) {
            for(size_t n=std::min(closing.size()-1,output.size());n>0;--n)
                if(std::equal(output.end()-n,output.end(),closing.begin()))return take(closing,n,true);
        }
        return 0;
    }
};
