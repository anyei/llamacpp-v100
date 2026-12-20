// #165 P6 gate tool: render a chat template over OpenAI-style cases with common's chat layer.
// usage: chat-render <template.jinja> <cases.json> ; cases = [{"name", "messages", "tools"?, "kwargs"?, "enable_thinking"?, "add_generation_prompt"?}]
#include "chat.h"
#include <nlohmann/json.hpp>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <iostream>
using J = nlohmann::ordered_json;
static J parse(const std::string & s) { return J::parse(s); }
static std::string slurp(const char * p) { std::ifstream f(p); std::stringstream ss; ss << f.rdbuf(); return ss.str(); }
int main(int argc, char ** argv) {
    if (argc < 3) { fprintf(stderr, "usage\n"); return 2; }
    const std::string src = slurp(argv[1]);
    J cases = parse(slurp(argv[2]));
    auto tmpls = common_chat_templates_init(nullptr, src, "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>");
    int rc = 0;
    for (auto & c : cases) {
        common_chat_templates_inputs in;
        in.use_jinja = true;
        in.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
        in.messages = common_chat_msgs_parse_oaicompat(c.at("messages"));
        if (c.contains("tools")) in.tools = common_chat_tools_parse_oaicompat(c.at("tools"));
        if (c.contains("enable_thinking")) in.enable_thinking = c.at("enable_thinking").template get<bool>();
        if (c.contains("add_generation_prompt")) in.add_generation_prompt = c.at("add_generation_prompt").template get<bool>();
        if (c.contains("kwargs")) for (auto & [k, v] : c.at("kwargs").items()) in.chat_template_kwargs[k] = v.dump();
        std::cout << "=== " << c.at("name").template get<std::string>() << "\n";
        try {
            auto p = common_chat_templates_apply(tmpls.get(), in);
            std::cout << p.prompt << "\n=== format " << (int) p.format << "\n";
            if (c.contains("outputs")) {
                common_chat_parser_params pp(p);
                pp.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
                if (!p.parser.empty()) pp.parser.load(p.parser);
                std::cout << "--- parser " << (p.parser.empty() ? "EMPTY" : "set") << " gen_prompt=" << J(p.generation_prompt).dump() << " end_tags=" << p.thinking_end_tags.size() << "\n";
                for (auto & o : c.at("outputs")) {
                    common_chat_msg msg;
                    try { msg = common_chat_parse(o.template get<std::string>(), false, pp); }
                    catch (const std::exception & e) { std::cout << "--- parse ERROR " << e.what() << "\n"; continue; }
                    catch (...) { std::cout << "--- parse ERROR (non-std)\n"; continue; }
                    std::cout << "--- parse: reasoning=" << J(msg.reasoning_content).dump() << " content=" << J(msg.content).dump();
                    for (auto & tc : msg.tool_calls) std::cout << " call " << tc.name << " " << tc.arguments;
                    std::cout << "\n";
                }
            }
        } catch (const std::exception & e) {
            std::cout << "ERROR: " << e.what() << "\n"; rc = 1;
        }
    }
    return rc;
}
