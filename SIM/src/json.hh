#ifndef XENA_JSON_HH
#define XENA_JSON_HH


#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace xena {

class Json {
public:
    enum Type { NUL, BOOL, NUM, STR, ARR, OBJ };
    Type type = NUL;
    bool boolean = false;
    double number = 0.0;
    std::string text;
    std::vector<Json> items;
    std::vector<std::pair<std::string, Json>> members;

    Json() = default;

    static Json makeNull() { return Json(); }
    static Json makeBool(bool b) { Json j; j.type = BOOL; j.boolean = b; return j; }
    static Json makeNum(double d) { Json j; j.type = NUM; j.number = d; return j; }
    static Json makeStr(const std::string& s) { Json j; j.type = STR; j.text = s; return j; }
    static Json makeArr() { Json j; j.type = ARR; return j; }
    static Json makeObj() { Json j; j.type = OBJ; return j; }

    bool isNull()  const { return type == NUL; }
    bool isObj()   const { return type == OBJ; }
    bool isArr()   const { return type == ARR; }
    bool isNum()   const { return type == NUM; }
    bool isStr()   const { return type == STR; }
    bool isBool()  const { return type == BOOL; }

    const Json* find(const std::string& key) const {
        if (type != OBJ) return nullptr;
        for (const auto& kv : members)
            if (kv.first == key) return &kv.second;
        return nullptr;
    }
    void set(const std::string& key, Json v) {
        for (auto& kv : members)
            if (kv.first == key) { kv.second = std::move(v); return; }
        members.emplace_back(key, std::move(v));
    }
    void push(Json v) { items.push_back(std::move(v)); }

    const Json& at(const std::string& key) const {
        const Json* p = find(key);
        if (!p) throw std::runtime_error("json: missing key '" + key + "'");
        return *p;
    }
    const Json& at(size_t i) const {
        if (type != ARR || i >= items.size())
            throw std::runtime_error("json: array index out of range");
        return items[i];
    }

    double numOr(const std::string& k, double def) const {
        const Json* p = find(k); return (p && p->isNum()) ? p->number : def;
    }
    int intOr(const std::string& k, int def) const {
        const Json* p = find(k); return (p && p->isNum()) ? (int)p->number : def;
    }
    long longOr(const std::string& k, long def) const {
        const Json* p = find(k); return (p && p->isNum()) ? (long)p->number : def;
    }
    bool boolOr(const std::string& k, bool def) const {
        const Json* p = find(k);
        if (p && p->isBool()) return p->boolean;
        if (p && p->isNum()) return p->number != 0;
        return def;
    }
    std::string strOr(const std::string& k, const std::string& def) const {
        const Json* p = find(k); return (p && p->isStr()) ? p->text : def;
    }
    std::vector<double> numArrOr(const std::string& k, std::vector<double> def) const {
        const Json* p = find(k);
        if (!p || !p->isArr()) return def;
        std::vector<double> out;
        for (const auto& v : p->items) if (v.isNum()) out.push_back(v.number);
        return out;
    }
    std::vector<std::string> strArrOr(const std::string& k, std::vector<std::string> def) const {
        const Json* p = find(k);
        if (!p || !p->isArr()) return def;
        std::vector<std::string> out;
        for (const auto& v : p->items) if (v.isStr()) out.push_back(v.text);
        return out;
    }

    static Json parse(const std::string& s) {
        Parser p{s};
        Json v = p.parseValue();
        p.ws();
        if (p.i != s.size())
            throw std::runtime_error("json: trailing content at offset " + std::to_string(p.i));
        return v;
    }
    static Json parseFile(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("json: cannot open file: " + path);
        std::string s((std::istreambuf_iterator<char>(f)),
                      std::istreambuf_iterator<char>());
        return parse(s);
    }

    std::string dump(int indent = 2) const { return dumpImpl(indent, 0); }

private:
    std::string dumpImpl(int indent, int level) const {
        const std::string pad(indent > 0 ? indent * (size_t)level : 0, ' ');
        const std::string pad1(indent > 0 ? indent * (size_t)(level + 1) : 0, ' ');
        const std::string nl = indent > 0 ? "\n" : "";
        const std::string sp = indent > 0 ? " " : "";
        switch (type) {
        case NUL:  return "null";
        case BOOL: return boolean ? "true" : "false";
        case NUM: {
            if (!std::isfinite(number)) return "null";
            char buf[40];
            std::snprintf(buf, sizeof buf, "%.10g", number);
            return buf;
        }
        case STR: {
            std::string out = "\"";
            for (char c : text) {
                switch (c) {
                case '"':  out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                case '\b': out += "\\b"; break;
                case '\f': out += "\\f"; break;
                default:
                    if ((unsigned char)c < 0x20) {
                        char b[8]; std::snprintf(b, sizeof b, "\\u%04x", c);
                        out += b;
                    } else out += c;
                }
            }
            return out + "\"";
        }
        case ARR: {
            if (items.empty()) return "[]";
            std::string out = "[" + nl;
            for (size_t i = 0; i < items.size(); ++i) {
                out += pad1 + items[i].dumpImpl(indent, level + 1);
                if (i + 1 < items.size()) out += ",";
                out += nl;
            }
            return out + pad + "]";
        }
        case OBJ: {
            if (members.empty()) return "{}";
            std::string out = "{" + nl;
            for (size_t i = 0; i < members.size(); ++i) {
                Json key = makeStr(members[i].first);
                out += pad1 + key.dumpImpl(indent, level + 1) + ":" + sp +
                       members[i].second.dumpImpl(indent, level + 1);
                if (i + 1 < members.size()) out += ",";
                out += nl;
            }
            return out + pad + "}";
        }
        }
        return "null";
    }

    struct Parser {
        const std::string& s;
        size_t i = 0;
        int depth = 0;

        void ws() {
            while (i < s.size() && (unsigned char)s[i] <= ' ') ++i;
        }
        char peek() {
            if (i >= s.size()) throw std::runtime_error("json: unexpected end of input");
            return s[i];
        }
        void expect(const char* lit) {
            size_t n = std::char_traits<char>::length(lit);
            if (i + n > s.size() || s.compare(i, n, lit) != 0)
                throw std::runtime_error(std::string("json: expected '") + lit + "' at " + std::to_string(i));
            i += n;
        }

        Json parseValue() {
            if (++depth > 256) throw std::runtime_error("json: too deep");
            ws();
            char c = peek();
            Json v;
            switch (c) {
            case '{': {
                ++i; v.type = OBJ; ws();
                if (peek() == '}') { ++i; break; }
                while (true) {
                    ws();
                    std::string key = parseString();
                    ws(); expect(":");
                    Json val = parseValue();
                    v.members.emplace_back(std::move(key), std::move(val));
                    ws();
                    char d = peek();
                    if (d == ',') { ++i; continue; }
                    if (d == '}') { ++i; break; }
                    throw std::runtime_error("json: expected ',' or '}'");
                }
                break;
            }
            case '[': {
                ++i; v.type = ARR; ws();
                if (peek() == ']') { ++i; break; }
                while (true) {
                    v.items.push_back(parseValue());
                    ws();
                    char d = peek();
                    if (d == ',') { ++i; continue; }
                    if (d == ']') { ++i; break; }
                    throw std::runtime_error("json: expected ',' or ']'");
                }
                break;
            }
            case '"':
                v.type = STR; v.text = parseString(); break;
            case 't': expect("true");  v.type = BOOL; v.boolean = true;  break;
            case 'f': expect("false"); v.type = BOOL; v.boolean = false; break;
            case 'n': expect("null");  v.type = NUL; break;
            default:
                v.type = NUM; v.number = parseNumber(); break;
            }
            --depth;
            return v;
        }

        std::string parseString() {
            if (peek() != '"') throw std::runtime_error("json: expected string");
            ++i;
            std::string out;
            while (true) {
                if (i >= s.size()) throw std::runtime_error("json: unterminated string");
                char c = s[i++];
                if (c == '"') break;
                if (c == '\\') {
                    if (i >= s.size()) throw std::runtime_error("json: bad escape");
                    char e = s[i++];
                    switch (e) {
                    case '"':  out += '"';  break;
                    case '\\': out += '\\'; break;
                    case '/':  out += '/';  break;
                    case 'b':  out += '\b'; break;
                    case 'f':  out += '\f'; break;
                    case 'n':  out += '\n'; break;
                    case 'r':  out += '\r'; break;
                    case 't':  out += '\t'; break;
                    case 'u': {
                        if (i + 4 > s.size()) throw std::runtime_error("json: bad \\u escape");
                        unsigned code = 0;
                        for (int k = 0; k < 4; ++k) {
                            char h = s[i++];
                            code <<= 4;
                            if (h >= '0' && h <= '9') code += h - '0';
                            else if (h >= 'a' && h <= 'f') code += h - 'a' + 10;
                            else if (h >= 'A' && h <= 'F') code += h - 'A' + 10;
                            else throw std::runtime_error("json: bad hex digit");
                        }
                        if (code < 0x80) out += (char)code;
                        else if (code < 0x800) {
                            out += (char)(0xC0 | (code >> 6));
                            out += (char)(0x80 | (code & 0x3F));
                        } else {
                            out += (char)(0xE0 | (code >> 12));
                            out += (char)(0x80 | ((code >> 6) & 0x3F));
                            out += (char)(0x80 | (code & 0x3F));
                        }
                        break;
                    }
                    default: throw std::runtime_error("json: unknown escape");
                    }
                } else out += c;
            }
            return out;
        }

        double parseNumber() {
            size_t j = i;
            while (j < s.size() && (std::isdigit((unsigned char)s[j]) ||
                                    s[j] == '-' || s[j] == '+' || s[j] == '.' ||
                                    s[j] == 'e' || s[j] == 'E')) ++j;
            if (j == i) throw std::runtime_error("json: bad number");
            double d = std::strtod(s.substr(i, j - i).c_str(), nullptr);
            i = j;
            return d;
        }
    };
};

}

#endif
