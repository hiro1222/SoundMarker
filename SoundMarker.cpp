#define NOMINMAX
#include <windows.h>
#include <GL/glew.h>
#include <GLFW/glfw3.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>
#include <assimp/Importer.hpp>
#include <assimp/scene.h>
#include <assimp/postprocess.h>
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cwchar>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include <nlohmann/json.hpp>

#define MINIAUDIO_IMPLEMENTATION 
#include "miniaudio.h"

#pragma comment(lib, "opengl32.lib")

// ============================================================
//  データの形
// ============================================================
struct Vertex {
    glm::vec3 pos;
    glm::vec3 normal;
};

// GPU に送るメッシュ
struct GpuMesh {
    GLuint  vao = 0, vbo = 0, ebo = 0;
    GLsizei indexCount = 0;
    GLenum  mode = GL_TRIANGLES;
    glm::mat4 model = glm::mat4(1.0f);
};

//ボーン設定用
struct Influence {
    int   bone[4] = { 0, 0, 0, 0 };
    float weight[4] = { 0, 0, 0, 0 };
    int   count = 0;
};

// アニメーションで動かすメッシュ
struct AnimMesh {
    GpuMesh gpu;
    std::string nodeName;
    std::vector<Vertex> bindVerts; 
    std::vector<Vertex> skinnedVerts; 

    bool hasBones = false;
    std::vector<std::string> boneNames;
    std::vector<glm::mat4>   boneOffsets; 
    std::vector<Influence>   influences; 
};

// Assimp の行列 → GLM の行列（並び順が逆なので転置する）
static glm::mat4 ToGlm(const aiMatrix4x4& m) {
    return glm::transpose(glm::make_mat4(&m.a1));
}

// ============================================================
//  頂点データを GPU に送る
// ============================================================
static GpuMesh MakeGpuMesh(const std::vector<Vertex>& verts,
    const std::vector<unsigned>& indices, GLenum mode, GLenum usage)
{
    GpuMesh g;
    g.indexCount = (GLsizei)indices.size();
    g.mode = mode;

    glGenVertexArrays(1, &g.vao);
    glBindVertexArray(g.vao);

    glGenBuffers(1, &g.vbo);
    glBindBuffer(GL_ARRAY_BUFFER, g.vbo);
    glBufferData(GL_ARRAY_BUFFER, verts.size() * sizeof(Vertex), verts.data(), usage);

    glGenBuffers(1, &g.ebo);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, g.ebo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, indices.size() * sizeof(unsigned), indices.data(), GL_STATIC_DRAW);

    // 0番 = 位置, 1番 = 法線（シェーダーの layout(location=…) と対応）
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(Vertex), (void*)offsetof(Vertex, pos));
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, sizeof(Vertex), (void*)offsetof(Vertex, normal));

    glBindVertexArray(0);
    return g;
}

// GPU に送ったデータを消す
static void FreeGpuMesh(GpuMesh& g) {
    if (g.vao) glDeleteVertexArrays(1, &g.vao);
    if (g.vbo) glDeleteBuffers(1, &g.vbo);
    if (g.ebo) glDeleteBuffers(1, &g.ebo);
    g.vao = g.vbo = g.ebo = 0;
}

// ============================================================
//  FBX のノードをたどって、メッシュを全部読み込む
// ============================================================
static void CollectMeshes(const aiScene* scene, const aiNode* node, const glm::mat4& parent,
    std::vector<AnimMesh>& out, glm::vec3& bmin, glm::vec3& bmax)
{
    glm::mat4 global = parent * ToGlm(node->mTransformation);

    for (unsigned m = 0; m < node->mNumMeshes; ++m) {
        const aiMesh* mesh = scene->mMeshes[node->mMeshes[m]];
        AnimMesh am;
        am.nodeName = node->mName.C_Str();

        // ---- 頂点 ----
        am.bindVerts.resize(mesh->mNumVertices);
        for (unsigned i = 0; i < mesh->mNumVertices; ++i) {
            const aiVector3D& p = mesh->mVertices[i];
            am.bindVerts[i].pos = glm::vec3(p.x, p.y, p.z);
            am.bindVerts[i].normal = mesh->HasNormals()
                ? glm::vec3(mesh->mNormals[i].x, mesh->mNormals[i].y, mesh->mNormals[i].z)
                : glm::vec3(0, 1, 0);

            glm::vec3 w = glm::vec3(global * glm::vec4(am.bindVerts[i].pos, 1.0f));
            bmin = glm::min(bmin, w);
            bmax = glm::max(bmax, w);
        }
        am.skinnedVerts = am.bindVerts;

        // ---- ボーンとウェイト ----
        if (mesh->HasBones()) {
            am.hasBones = true;
            am.influences.resize(mesh->mNumVertices);
            for (unsigned b = 0; b < mesh->mNumBones; ++b) {
                const aiBone* bone = mesh->mBones[b];
                am.boneNames.push_back(bone->mName.C_Str());
                am.boneOffsets.push_back(ToGlm(bone->mOffsetMatrix));
                for (unsigned k = 0; k < bone->mNumWeights; ++k) {
                    Influence& inf = am.influences[bone->mWeights[k].mVertexId];
                    if (inf.count < 4) {
                        inf.bone[inf.count] = (int)b;
                        inf.weight[inf.count] = bone->mWeights[k].mWeight;
                        inf.count++;
                    }
                }
            }
        }

        // ---- 面 ----
        std::vector<unsigned> indices;
        for (unsigned f = 0; f < mesh->mNumFaces; ++f) {
            const aiFace& face = mesh->mFaces[f];
            if (face.mNumIndices != 3) continue;
            indices.insert(indices.end(), face.mIndices, face.mIndices + 3);
        }

        am.gpu = MakeGpuMesh(am.bindVerts, indices, GL_TRIANGLES,
            am.hasBones ? GL_DYNAMIC_DRAW : GL_STATIC_DRAW);
        am.gpu.model = global;
        out.push_back(am);
    }

    for (unsigned c = 0; c < node->mNumChildren; ++c)
        CollectMeshes(scene, node->mChildren[c], global, out, bmin, bmax);
}

// ============================================================
//  アニメーション：キーフレームの補間
// ============================================================
// times[i] <= t < times[i+1] となる i を探す
template <typename Key>
static unsigned FindKey(const Key* keys, unsigned count, double t) {
    for (unsigned i = 0; i + 1 < count; ++i)
        if (t < keys[i + 1].mTime) return i;
    return count - 1;
}

// 2 つのキーの間で、どれくらい進んだか（0.0〜1.0）
template <typename Key>
static float KeyFactor(const Key* keys, unsigned count, unsigned i, double t) {
    if (i + 1 >= count) return 0.0f;
    double span = keys[i + 1].mTime - keys[i].mTime;
    if (span <= 0.0) return 0.0f;
    return (float)std::clamp((t - keys[i].mTime) / span, 0.0, 1.0);
}

// 時刻 t（ティック）での、そのノードのローカル行列
static glm::mat4 EvaluateChannel(const aiNodeAnim* ch, double t)
{
    // 位置（線形補間）
    aiVector3D pos(0, 0, 0);
    if (ch->mNumPositionKeys > 0) {
        unsigned i = FindKey(ch->mPositionKeys, ch->mNumPositionKeys, t);
        float    a = KeyFactor(ch->mPositionKeys, ch->mNumPositionKeys, i, t);
        pos = ch->mPositionKeys[i].mValue;
        if (a > 0.0f) pos = pos + (ch->mPositionKeys[i + 1].mValue - pos) * a;
    }
    // 回転（球面線形補間）
    aiQuaternion rot;
    if (ch->mNumRotationKeys > 0) {
        unsigned i = FindKey(ch->mRotationKeys, ch->mNumRotationKeys, t);
        float    a = KeyFactor(ch->mRotationKeys, ch->mNumRotationKeys, i, t);
        rot = ch->mRotationKeys[i].mValue;
        if (a > 0.0f)
            aiQuaternion::Interpolate(rot, ch->mRotationKeys[i].mValue,
                ch->mRotationKeys[i + 1].mValue, a);
        rot.Normalize();
    }
    // スケール（線形補間）
    aiVector3D scl(1, 1, 1);
    if (ch->mNumScalingKeys > 0) {
        unsigned i = FindKey(ch->mScalingKeys, ch->mNumScalingKeys, t);
        float    a = KeyFactor(ch->mScalingKeys, ch->mNumScalingKeys, i, t);
        scl = ch->mScalingKeys[i].mValue;
        if (a > 0.0f) scl = scl + (ch->mScalingKeys[i + 1].mValue - scl) * a;
    }

    // 移動 × 回転 × スケール の順で 1 つの行列にまとめる
    aiMatrix4x4 m(scl, rot, pos);
    return ToGlm(m);
}

// ノードの階層をたどり、全ノードの「ワールド行列」を計算する
static void EvaluateNodes(const aiNode* node, const glm::mat4& parent, double t,
    const std::unordered_map<std::string, const aiNodeAnim*>& channels,
    std::unordered_map<std::string, glm::mat4>& globals)
{
    std::string name = node->mName.C_Str();
    glm::mat4 local;
    auto it = channels.find(name);
    if (it != channels.end()) local = EvaluateChannel(it->second, t);   // アニメあり
    else                      local = ToGlm(node->mTransformation);     // アニメなし

    glm::mat4 global = parent * local;
    globals[name] = global;

    for (unsigned c = 0; c < node->mNumChildren; ++c)
        EvaluateNodes(node->mChildren[c], global, t, channels, globals);
}

// ボーンの動きに合わせて頂点を動かす（スキニング）
static void SkinMesh(AnimMesh& am, const std::unordered_map<std::string, glm::mat4>& globals)
{
    // 各ボーンの最終行列 = ボーンの今のワールド行列 × オフセット行列
    std::vector<glm::mat4> boneMats(am.boneNames.size(), glm::mat4(1.0f));
    for (size_t b = 0; b < am.boneNames.size(); ++b) {
        auto it = globals.find(am.boneNames[b]);
        if (it != globals.end()) boneMats[b] = it->second * am.boneOffsets[b];
    }

    // ウェイトの無い頂点は、メッシュのノードに付いていく
    glm::mat4 nodeMat(1.0f);
    auto nit = globals.find(am.nodeName);
    if (nit != globals.end()) nodeMat = nit->second;

    for (size_t v = 0; v < am.bindVerts.size(); ++v) {
        const Influence& inf = am.influences[v];
        glm::mat4 M(0.0f);
        float total = 0.0f;
        for (int k = 0; k < inf.count; ++k) {
            M += boneMats[inf.bone[k]] * inf.weight[k];
            total += inf.weight[k];
        }
        if (total > 0.0f) M /= total;   // ウェイトの合計を 1 にそろえる
        else              M = nodeMat;

        am.skinnedVerts[v].pos = glm::vec3(M * glm::vec4(am.bindVerts[v].pos, 1.0f));
        am.skinnedVerts[v].normal = glm::mat3(M) * am.bindVerts[v].normal;
    }
}

// 指定フレームのポーズにする
static void ApplyPose(const aiScene* scene, const aiAnimation* anim,
    const std::unordered_map<std::string, const aiNodeAnim*>& channels,
    double seconds, std::vector<AnimMesh>& meshes)
{
    double tps = (anim && anim->mTicksPerSecond != 0) ? anim->mTicksPerSecond : 25.0;
    double t = seconds * tps;
    if (anim) t = std::min(t, anim->mDuration);

    std::unordered_map<std::string, glm::mat4> globals;
    EvaluateNodes(scene->mRootNode, glm::mat4(1.0f), t, channels, globals);

    for (AnimMesh& am : meshes) {
        if (am.hasBones) {
            SkinMesh(am, globals);
            am.gpu.model = glm::mat4(1.0f);   // 頂点がもうワールド位置にあるので不要
            glBindBuffer(GL_ARRAY_BUFFER, am.gpu.vbo);
            glBufferSubData(GL_ARRAY_BUFFER, 0,
                am.skinnedVerts.size() * sizeof(Vertex), am.skinnedVerts.data());
        }
        else {
            // ボーンの無いメッシュ（武器など）はノードごと動かす
            auto it = globals.find(am.nodeName);
            if (it != globals.end()) am.gpu.model = it->second;
        }
    }
}

// ============================================================
//  サウンド：キュー（タイムラインに置いた音 1 つ分）
// ============================================================
struct Cue {
    std::string path;              // ファイルの場所（UTF-8）
    std::string relPath;           // プロジェクトからの相対パス（Audio/SE/xxx.wav）
    std::string name;              // 表示名（ファイル名）
    ma_sound    sound;             // 再生用
    bool        loaded = false;
    double      startSec = 0.0;   // 鳴り始める時刻（秒で持つ → FPS を変えてもずれない）
    int         lane = 0;     // 何段目のトラックか
    float       volumeDb = 0.0f;  // 音量（dB）
    double      lengthSec = 0.0;   // 音の長さ（秒）
    std::vector<float> peaks;      // 波形表示用（短い区間ごとの最大値）
    double      peaksPerSec = 1000.0;

    Cue() = default;
    Cue(const Cue&) = delete;              // ma_sound はコピーできないので禁止
    Cue& operator=(const Cue&) = delete;
    ~Cue() { if (loaded) ma_sound_uninit(&sound); }
};

using CueList = std::vector<std::unique_ptr<Cue>>;

static std::string FileNameOf(const std::string& path) {
    size_t p = path.find_last_of("/\\");
    return (p == std::string::npos) ? path : path.substr(p + 1);
}

static std::string LowerExt(const std::string& path) {
    size_t p = path.find_last_of('.');
    if (p == std::string::npos) return "";
    std::string e = path.substr(p + 1);
    for (char& ch : e) ch = (char)std::tolower((unsigned char)ch);
    return e;
}

#ifdef _WIN32
// UTF-8 → Windows の文字列（日本語のファイル名を開くため）
static std::wstring Widen(const std::string& s) {
    int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    if (n <= 0) return L"";
    std::wstring w(n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, &w[0], n);
    w.resize(std::wcslen(w.c_str()));
    return w;
}
#endif

// 音ファイルを読み込んでキューを作る（失敗したら nullptr）
static std::unique_ptr<Cue> LoadCue(ma_engine* engine, const std::string& path)
{
    auto cue = std::make_unique<Cue>();
    cue->path = path;
    cue->name = FileNameOf(path);

    // ---- 再生用 ----
#ifdef _WIN32
    std::wstring wpath = Widen(path);
    ma_result r = ma_sound_init_from_file_w(engine, wpath.c_str(), MA_SOUND_FLAG_DECODE,
        nullptr, nullptr, &cue->sound);
#else
    ma_result r = ma_sound_init_from_file(engine, path.c_str(), MA_SOUND_FLAG_DECODE,
        nullptr, nullptr, &cue->sound);
#endif
    if (r != MA_SUCCESS) return nullptr;
    cue->loaded = true;

    // ---- 波形用：モノラルにまとめて全部読み、区間ごとの最大値を取る ----
    ma_decoder_config cfg = ma_decoder_config_init(ma_format_f32, 1, 0);
    ma_decoder dec;
#ifdef _WIN32
    r = ma_decoder_init_file_w(wpath.c_str(), &cfg, &dec);
#else
    r = ma_decoder_init_file(path.c_str(), &cfg, &dec);
#endif
    if (r == MA_SUCCESS) {
        ma_uint32 rate = dec.outputSampleRate;
        ma_uint32 perPeak = std::max<ma_uint32>(1, rate / 1000);   // 約 1 ミリ秒ごと
        cue->peaksPerSec = (double)rate / perPeak;

        std::vector<float> buf(4096);
        float cur = 0.0f;
        ma_uint32 count = 0;
        ma_uint64 total = 0;
        for (;;) {
            ma_uint64 got = 0;
            ma_result rr = ma_decoder_read_pcm_frames(&dec, buf.data(), buf.size(), &got);
            for (ma_uint64 i = 0; i < got; ++i) {
                cur = std::max(cur, std::fabs(buf[i]));
                if (++count == perPeak) { cue->peaks.push_back(cur); cur = 0.0f; count = 0; }
            }
            total += got;
            if (rr != MA_SUCCESS || got == 0) break;
        }
        if (count > 0) cue->peaks.push_back(cur);
        cue->lengthSec = (double)total / rate;
        ma_decoder_uninit(&dec);
    }
    if (cue->lengthSec <= 0.0) {
        float len = 0.0f;
        ma_sound_get_length_in_seconds(&cue->sound, &len);
        cue->lengthSec = len;
    }
    return cue;
}

// ファイルが見つからない音（配置データだけ残して、赤く表示する）
static std::unique_ptr<Cue> MakeMissingCue(const std::string& relPath)
{
    auto cue = std::make_unique<Cue>();
    cue->relPath = relPath;
    cue->name = FileNameOf(relPath) + "（見つかりません）";
    cue->lengthSec = 0.5;          // 長さが分からないので仮の長さ
    return cue;
}

// offsetSec 秒の位置から鳴らす（0 なら頭から）
static void PlayCueFrom(Cue& c, double offsetSec) {
    if (!c.loaded) return;
    ma_sound_seek_to_second(&c.sound, (float)std::max(0.0, offsetSec));
    ma_sound_start(&c.sound);
}

static void StopAll(CueList& cues) {
    for (auto& c : cues) if (c->loaded) ma_sound_stop(&c->sound);
}

// 再生中に「キューの開始フレーム」を通り過ぎたか
static bool Crossed(double prevFrame, double nowFrame, double cueFrame)
{
    if (nowFrame >= prevFrame)                                   // ふつうに進んだ
        return prevFrame < cueFrame && cueFrame <= nowFrame;
    return prevFrame < cueFrame || cueFrame <= nowFrame;         // ループで先頭に戻った
}

// 指定した時間帯で、他の音と重ならないトラックを探す
static int FindFreeLane(const CueList& cues, double startSec, double lengthSec)
{
    for (int lane = 0; ; ++lane) {
        bool free = true;
        for (auto& c : cues) {
            if (c->lane != lane) continue;
            bool overlap = startSec < c->startSec + c->lengthSec && c->startSec < startSec + lengthSec;
            if (overlap) { free = false; break; }
        }
        if (free) return lane;
    }
}

// ============================================================
//  タイムライン
// ============================================================
struct TimelineState {
    float  pxPerFrame = 14.0f;     // ズーム（1 フレームあたりのピクセル）
    bool   snap = true;            // フレーム単位に吸着させる
    Cue* selected = nullptr;
    double dragStartSec = 0.0;     // ドラッグ開始時の位置
    int    dragStartLane = 0;
};

// 色を少しずつ変える（トラックごとに見分けやすく）
static ImU32 LaneColor(int lane, bool selected) {
    static const ImVec4 base[] = {
        {0.20f, 0.55f, 0.65f, 1}, {0.55f, 0.45f, 0.75f, 1}, {0.70f, 0.50f, 0.25f, 1},
        {0.35f, 0.60f, 0.35f, 1}, {0.70f, 0.35f, 0.40f, 1}, {0.40f, 0.50f, 0.70f, 1},
    };
    ImVec4 c = base[lane % 6];
    if (selected) { c.x = std::min(1.0f, c.x + 0.2f); c.y = std::min(1.0f, c.y + 0.2f); c.z = std::min(1.0f, c.z + 0.2f); }
    return ImGui::ColorConvertFloat4ToU32(c);
}

// タイムラインを描いて操作を受け付ける。再生位置を手で動かしたら scrubbed = true
// サウンド一覧からタイムラインに落とされた時の情報
struct TimelineDrop {
    bool   dropped = false;
    int    audioIndex = -1;    // サウンド一覧の何番目か
    double frame = 0.0;        // 落とした位置
    int    lane = 0;
};

static void DrawTimeline(CueList& cues, TimelineState& tl, double& frame,
    double fps, int totalFrames, bool& scrubbed, bool& changed, TimelineDrop& drop)
{
    const float rulerH = 26.0f;    // 目盛りの高さ
    const float laneH = 56.0f;    // トラック 1 段の高さ
    const float leftPad = 10.0f;

    // 段数と長さ（音がアニメより長くはみ出しても表示する）
    int laneCount = 4;
    double endFrame = totalFrames;
    for (auto& c : cues) {
        laneCount = std::max(laneCount, c->lane + 2);   // 常に 1 段は空きを用意
        endFrame = std::max(endFrame, (c->startSec + c->lengthSec) * fps);
    }
    const float contentW = leftPad + (float)(endFrame + 15.0) * tl.pxPerFrame;
    const float contentH = rulerH + laneCount * laneH;

    ImGui::BeginChild("canvas", ImVec2(0, 0), 0, ImGuiWindowFlags_HorizontalScrollbar);
    ImGuiIO& io = ImGui::GetIO();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const ImVec2 start = ImGui::GetCursorScreenPos();          // スクロール込みの左上
    const ImVec2 winPos = ImGui::GetWindowPos();
    const ImVec2 winSz = ImGui::GetWindowSize();
    const float  ox = start.x + leftPad;                         // 0 フレームの x 座標
    auto toX = [&](double f) { return ox + (float)f * tl.pxPerFrame; };

    // Ctrl + ホイールでズーム
    if (ImGui::IsWindowHovered() && io.KeyCtrl && io.MouseWheel != 0.0f)
        tl.pxPerFrame = std::clamp(tl.pxPerFrame * std::pow(1.2f, io.MouseWheel), 2.0f, 80.0f);

    // ---- 背景（トラック）----
    for (int i = 0; i < laneCount; ++i) {
        float y0 = start.y + rulerH + i * laneH;
        ImU32 col = (i % 2 == 0) ? IM_COL32(40, 44, 52, 255) : IM_COL32(46, 50, 59, 255);
        dl->AddRectFilled(ImVec2(winPos.x, y0), ImVec2(winPos.x + std::max(winSz.x, contentW), y0 + laneH), col);
    }
    // アニメの終わりより後ろは暗くする
    dl->AddRectFilled(ImVec2(toX(totalFrames), start.y),
        ImVec2(winPos.x + std::max(winSz.x, contentW), start.y + contentH),
        IM_COL32(0, 0, 0, 90));
    dl->AddLine(ImVec2(toX(totalFrames), start.y), ImVec2(toX(totalFrames), start.y + contentH),
        IM_COL32(255, 210, 90, 200), 1.5f);   // アニメの最後のフレーム

    // ---- 目盛り ----
    dl->AddRectFilled(ImVec2(winPos.x, start.y), ImVec2(winPos.x + std::max(winSz.x, contentW), start.y + rulerH),
        IM_COL32(30, 33, 39, 255));
    int labelStep = 1;
    for (int s : { 1, 2, 5, 10, 15, 30, 60, 120, 300 }) {
        labelStep = s;
        if (s * tl.pxPerFrame >= 44.0f) break;
    }
    int fMin = std::max(0, (int)((winPos.x - ox) / tl.pxPerFrame) - 1);
    int fMax = (int)((winPos.x + winSz.x - ox) / tl.pxPerFrame) + 1;
    for (int f = fMin; f <= fMax; ++f) {
        float x = toX(f);
        if (f % labelStep == 0) {
            dl->AddLine(ImVec2(x, start.y + rulerH * 0.45f), ImVec2(x, start.y + contentH), IM_COL32(255, 255, 255, 40));
            char buf[16];
            snprintf(buf, sizeof(buf), "%d", f);
            dl->AddText(ImVec2(x + 3, start.y + 2), IM_COL32(200, 205, 212, 255), buf);
        }
        else if (tl.pxPerFrame >= 5.0f) {
            dl->AddLine(ImVec2(x, start.y + rulerH * 0.75f), ImVec2(x, start.y + contentH), IM_COL32(255, 255, 255, 14));
        }
    }

    // ---- 目盛りをクリック / ドラッグ → 再生位置を動かす ----
    ImGui::SetCursorScreenPos(start);
    ImGui::InvisibleButton("ruler", ImVec2(std::max(winSz.x - 20.0f, contentW), rulerH));
    if (ImGui::IsItemActive()) {
        double f = (io.MousePos.x - ox) / tl.pxPerFrame;
        if (tl.snap) f = std::round(f);
        frame = std::clamp(f, 0.0, (double)totalFrames);
        scrubbed = true;
    }

    // ---- 音のブロック ----
    const double pxPerSec = tl.pxPerFrame * fps;
    for (auto& up : cues) {
        Cue& c = *up;
        float x0 = toX(c.startSec * fps);
        float x1 = x0 + std::max(6.0f, (float)(c.lengthSec * pxPerSec));
        float y0 = start.y + rulerH + c.lane * laneH + 3.0f;
        float y1 = y0 + laneH - 6.0f;

        ImGui::PushID(&c);
        ImGui::SetCursorScreenPos(ImVec2(x0, y0));
        ImGui::InvisibleButton("cue", ImVec2(x1 - x0, y1 - y0));

        if (ImGui::IsItemActivated()) {            // 押した瞬間
            tl.selected = &c;
            tl.dragStartSec = c.startSec;
            tl.dragStartLane = c.lane;
        }
        if (ImGui::IsItemActive() && ImGui::IsMouseDragging(ImGuiMouseButton_Left, 2.0f)) {
            ImVec2 d = ImGui::GetMouseDragDelta(ImGuiMouseButton_Left);
            double f = tl.dragStartSec * fps + d.x / tl.pxPerFrame;   // 横 → 時間
            if (tl.snap) f = std::round(f);
            c.startSec = std::max(0.0, f) / fps;
            c.lane = std::max(0, tl.dragStartLane + (int)std::lround(d.y / laneH));   // 縦 → トラック
            changed = true;
        }
        if (ImGui::IsItemHovered() && !ImGui::IsItemActive())
            ImGui::SetTooltip("%s\n開始 %.1f F  /  長さ %.2f 秒\n%.1f dB",
                c.name.c_str(), c.startSec * fps, c.lengthSec, c.volumeDb);
        ImGui::PopID();

        // 描画
        bool sel = (tl.selected == &c);
        ImU32 blockCol = c.loaded ? LaneColor(c.lane, sel) : IM_COL32(170, 50, 50, 255);   // 見つからない音は赤
        dl->AddRectFilled(ImVec2(x0, y0), ImVec2(x1, y1), blockCol, 4.0f);
        dl->PushClipRect(ImVec2(x0, y0), ImVec2(x1, y1), true);

        // 波形（音量に合わせて高さも変える）
        if (!c.peaks.empty()) {
            float gain = std::min(1.0f, ma_volume_db_to_linear(c.volumeDb));
            float top = y0 + 20.0f, bottom = y1 - 3.0f;      // 名前の下に描く
            float mid = (top + bottom) * 0.5f;
            float half = (bottom - top) * 0.5f;
            float clipL = std::max(x0, winPos.x), clipR = std::min(x1, winPos.x + winSz.x);
            for (float x = clipL; x < clipR; x += 1.0f) {
                double t0 = (x - x0) / pxPerSec, t1 = (x + 1.0f - x0) / pxPerSec;
                size_t a = (size_t)(t0 * c.peaksPerSec), b = (size_t)(t1 * c.peaksPerSec) + 1;
                float p = 0.0f;
                for (size_t k = a; k < b && k < c.peaks.size(); ++k) p = std::max(p, c.peaks[k]);
                float hgt = std::max(0.5f, p * gain * half);
                dl->AddLine(ImVec2(x, mid - hgt), ImVec2(x, mid + hgt), IM_COL32(255, 255, 255, 170));
            }
        }
        dl->AddText(ImVec2(x0 + 5, y0 + 2), IM_COL32(255, 255, 255, 230), c.name.c_str());
        dl->PopClipRect();

        // 鳴り始めの印と、選択中の枠
        dl->AddTriangleFilled(ImVec2(x0, y0), ImVec2(x0 + 8, y0), ImVec2(x0, y0 + 8), IM_COL32(255, 255, 255, 220));
        if (sel) dl->AddRect(ImVec2(x0, y0), ImVec2(x1, y1), IM_COL32(255, 255, 255, 255), 4.0f, 0, 2.0f);
    }

    // ---- 再生位置の線 ----
    float px = toX(frame);
    dl->AddLine(ImVec2(px, start.y), ImVec2(px, start.y + contentH), IM_COL32(255, 80, 70, 255), 2.0f);
    dl->AddTriangleFilled(ImVec2(px - 6, start.y), ImVec2(px + 6, start.y), ImVec2(px, start.y + 9),
        IM_COL32(255, 80, 70, 255));

    // 何もない所をクリックしたら選択を外す
    if (ImGui::IsWindowHovered() && ImGui::IsMouseClicked(ImGuiMouseButton_Left) && !ImGui::IsAnyItemHovered())
        tl.selected = nullptr;

    // スクロールできる範囲を決める
    ImGui::SetCursorScreenPos(start);
    ImGui::Dummy(ImVec2(std::max(contentW, winSz.x - 20.0f), std::max(contentH, winSz.y - 20.0f)));

    // サウンド一覧からのドラッグ＆ドロップを受け取る
    if (ImGui::BeginDragDropTarget()) {
        if (const ImGuiPayload* pl = ImGui::AcceptDragDropPayload("SM_AUDIO")) {
            double f = (io.MousePos.x - ox) / tl.pxPerFrame;
            drop.dropped = true;
            drop.audioIndex = *(const int*)pl->Data;
            drop.frame = std::max(0.0, tl.snap ? std::round(f) : f);
            drop.lane = std::max(0, (int)((io.MousePos.y - start.y - rulerH) / laneH));
        }
        ImGui::EndDragDropTarget();
    }
    ImGui::EndChild();
}

// ドロップされたファイル（GLFW から呼ばれる）
static std::vector<std::string> g_droppedFiles;
static void OnDrop(GLFWwindow*, int count, const char** paths) {
    for (int i = 0; i < count; ++i) g_droppedFiles.push_back(paths[i]);
}

// ============================================================
//  アニメ素材（FBX 1 つ分）。モデル・アニメ・置いた音をまとめて持つ
// ============================================================
struct AnimAsset {
    std::string path, name;
    std::string relPath;                // プロジェクトからの相対パス（Animation/xxx.fbx）
    Assimp::Importer importer;          // scene の持ち主（これが消えると scene も消える）
    const aiScene* scene = nullptr;
    const aiAnimation* anim = nullptr;
    std::string animName = "(なし)";
    double durationSec = 0.0;
    double fileFps = 0.0;               // FBX に入っていたフレームレート
    std::unordered_map<std::string, const aiNodeAnim*> channels;   // ノード名 → キーフレーム
    std::vector<AnimMesh> meshes;
    GpuMesh   grid;
    glm::vec3 center = glm::vec3(0.0f);
    float     radius = 1.0f;
    CueList   cues;                     // このアニメに置いた音

    AnimAsset() = default;
    AnimAsset(const AnimAsset&) = delete;
    AnimAsset& operator=(const AnimAsset&) = delete;
    ~AnimAsset() {
        for (AnimMesh& m : meshes) FreeGpuMesh(m.gpu);
        FreeGpuMesh(grid);
    }
};

using AssetList = std::vector<std::unique_ptr<AnimAsset>>;

// 床のグリッドを作る
static GpuMesh MakeGrid(const glm::vec3& center, float radius, float y)
{
    std::vector<Vertex> verts;
    std::vector<unsigned> idx;
    const int   N = 10;
    const float step = radius * 0.4f;
    const float e = N * step;
    for (int i = -N; i <= N; ++i) {
        float t = i * step;
        verts.push_back({ {center.x + t, y, center.z - e}, {0, 0, 0} });
        verts.push_back({ {center.x + t, y, center.z + e}, {0, 0, 0} });
        verts.push_back({ {center.x - e, y, center.z + t}, {0, 0, 0} });
        verts.push_back({ {center.x + e, y, center.z + t}, {0, 0, 0} });
    }
    for (unsigned i = 0; i < verts.size(); ++i) idx.push_back(i);
    return MakeGpuMesh(verts, idx, GL_LINES, GL_STATIC_DRAW);
}

// FBX を読み込んで GPU に送る（失敗したら nullptr と error）
static std::unique_ptr<AnimAsset> LoadAsset(const std::string& path, std::string& error)
{
    auto a = std::make_unique<AnimAsset>();
    a->path = path;
    a->name = FileNameOf(path);

    // FBX の補助ノード（$AssimpFbx$_…）を作らないようにする
    a->importer.SetPropertyBool(AI_CONFIG_IMPORT_FBX_PRESERVE_PIVOTS, false);
    a->scene = a->importer.ReadFile(path,
        aiProcess_Triangulate | aiProcess_LimitBoneWeights | aiProcess_GenNormals);
    if (!a->scene) {
        error = a->importer.GetErrorString();
        return nullptr;
    }

    if (a->scene->mNumAnimations > 0) {
        a->anim = a->scene->mAnimations[0];
        double tps = a->anim->mTicksPerSecond != 0 ? a->anim->mTicksPerSecond : 25.0;
        a->durationSec = a->anim->mDuration / tps;
        a->fileFps = a->anim->mTicksPerSecond;
        a->animName = a->anim->mName.C_Str();
        for (unsigned i = 0; i < a->anim->mNumChannels; ++i)
            a->channels[a->anim->mChannels[i]->mNodeName.C_Str()] = a->anim->mChannels[i];
    }

    glm::vec3 bmin(FLT_MAX), bmax(-FLT_MAX);
    CollectMeshes(a->scene, a->scene->mRootNode, glm::mat4(1.0f), a->meshes, bmin, bmax);
    float floorY = 0.0f;
    if (!a->meshes.empty()) {
        a->center = (bmin + bmax) * 0.5f;
        a->radius = std::max(glm::length(bmax - bmin) * 0.5f, 0.001f);
        floorY = bmin.y;
    }
    a->grid = MakeGrid(a->center, a->radius, floorY);
    return a;
}

// ============================================================
//  プロジェクト（フォルダ 1 つ = プロジェクト 1 つ）
//
//    Harai_Battle/
//    ├─ Harai_Battle.smproj   ← 音の配置（JSON）
//    ├─ Animation/            ← ここの FBX がアニメ一覧に並ぶ
//    └─ Audio/                ← 音のライブラリ
// ============================================================
namespace fs = std::filesystem;
using json = nlohmann::json;

// UTF-8 の文字列 ⇔ パス（日本語のフォルダ名でも壊れないように）
static fs::path PathFromUtf8(const std::string& s) {
#if defined(__cpp_char8_t)
    return fs::path(std::u8string(s.begin(), s.end()));     // C++20
#else
    return fs::u8path(s);                                    // C++17
#endif
}
static std::string PathToUtf8(const fs::path& p) {
    auto u = p.u8string();
    return std::string(u.begin(), u.end());
}
static std::string GenericUtf8(const fs::path& p) {      // 区切りを「/」にそろえる
    auto u = p.generic_u8string();
    return std::string(u.begin(), u.end());
}

// サウンド一覧の 1 行
struct AudioEntry {
    std::string relPath;    // Audio/SE/se_swing.wav
    std::string absPath;    // 実際の場所
    std::string name;       // se_swing.wav
    std::string folder;     // SE（Audio 直下なら空）
};

struct Project {
    bool        open = false;
    fs::path    root;
    std::string name;
    bool        dirty = false;                      // 保存していない変更がある
    std::vector<AudioEntry> audio;
    json        orphans = json::object();           // FBX が見つからないアニメの配置（消さずに残す）

    fs::path AnimDir()  const { return root / "Animation"; }
    fs::path AudioDir() const { return root / "Audio"; }
    fs::path File()     const { return root / PathFromUtf8(name + ".smproj"); }
};

static bool IsAudioExt(const std::string& ext) { return ext == "wav" || ext == "mp3" || ext == "flac"; }

// フォルダの中から、指定した種類のファイルを全部探す（サブフォルダも）
static std::vector<fs::path> ScanFiles(const fs::path& dir, bool (*match)(const std::string& ext))
{
    std::vector<fs::path> out;
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) return out;
    for (auto it = fs::recursive_directory_iterator(dir, ec); !ec && it != fs::recursive_directory_iterator(); it.increment(ec)) {
        if (it->is_regular_file(ec) && match(LowerExt(PathToUtf8(it->path()))))
            out.push_back(it->path());
    }
    std::sort(out.begin(), out.end());
    return out;
}

static void RefreshAudioList(Project& prj)
{
    prj.audio.clear();
    for (const fs::path& p : ScanFiles(prj.AudioDir(), IsAudioExt)) {
        AudioEntry e;
        e.absPath = PathToUtf8(p);
        e.relPath = GenericUtf8(p.lexically_relative(prj.root));
        e.name = PathToUtf8(p.filename());
        fs::path sub = p.parent_path().lexically_relative(prj.AudioDir());
        e.folder = (sub == ".") ? "" : GenericUtf8(sub);
        prj.audio.push_back(e);
    }
    // Audio 直下の音を先に、その後はフォルダ名 → ファイル名の順
    std::stable_sort(prj.audio.begin(), prj.audio.end(), [](const AudioEntry& a, const AudioEntry& b) {
        if (a.folder.empty() != b.folder.empty()) return a.folder.empty();
        if (a.folder != b.folder) return a.folder < b.folder;
        return a.name < b.name;
        });
}

// 外のファイルをプロジェクトのフォルダにコピーする。
// 同じ名前のファイルがあれば、中身が同じならそれを使い、違えば「_1」などを付ける
static bool CopyIntoFolder(const fs::path& src, const fs::path& dstDir, fs::path& dst, std::string& error)
{
    std::error_code ec;
    fs::create_directories(dstDir, ec);
    // すでにフォルダの中にあるファイルなら、コピーしない
    fs::path rel = fs::weakly_canonical(src, ec).lexically_relative(fs::weakly_canonical(dstDir, ec));
    if (!rel.empty() && *rel.begin() != "..") { dst = src; return true; }

    fs::path stem = src.stem(), ext = src.extension();
    for (int n = 0; n < 1000; ++n) {
        fs::path name = stem;
        if (n > 0) name += PathFromUtf8("_" + std::to_string(n));
        name += ext;
        dst = dstDir / name;
        if (!fs::exists(dst, ec)) {
            if (fs::copy_file(src, dst, ec)) return true;
            error = ec.message();
            return false;
        }
        if (fs::file_size(dst, ec) == fs::file_size(src, ec)) return true;   // 同じファイルとみなす
    }
    error = "同じ名前のファイルが多すぎます";
    return false;
}

// 保存：アニメごとに、置いた音の一覧を書く
static bool SaveProject(Project& prj, const AssetList& assets, int fps, std::string& error)
{
    json root;
    root["version"] = 1;
    root["fps"] = fps;
    json anims = prj.orphans;                      // 見つからないアニメの分もそのまま残す
    for (const auto& a : assets) {
        if (a->relPath.empty()) continue;          // プロジェクトの外のファイルは保存しない
        json cues = json::array();
        for (const auto& c : a->cues) {
            cues.push_back({
                { "audio",    c->relPath },
                { "startSec", c->startSec },
                { "frame",    std::round(c->startSec * fps * 100.0) / 100.0 },   // 人が読む用
                { "lane",     c->lane },
                { "volumeDb", c->volumeDb },
                });
        }
        anims[a->relPath] = { { "cues", cues } };
    }
    root["animations"] = anims;

    std::ofstream ofs(prj.File(), std::ios::binary);
    if (!ofs) { error = "ファイルを書き込めません"; return false; }
    ofs << root.dump(2);
    prj.dirty = false;
    return true;
}

// 読み込み：.smproj の内容を、読み込み済みのアニメに当てはめる
static void LoadProjectData(Project& prj, AssetList& assets, ma_engine* engine, int& fpsOut, std::string& warning)
{
    prj.orphans = json::object();
    std::ifstream ifs(prj.File(), std::ios::binary);
    if (!ifs) return;                              // まだ保存していない新しいプロジェクト

    json root = json::parse(ifs, nullptr, false);  // 壊れていても例外を出さない
    if (root.is_discarded()) { warning = prj.name + ".smproj が壊れているため読み込めませんでした"; return; }

    fpsOut = root.value("fps", fpsOut);
    int missingAudio = 0;
    if (!root.contains("animations") || !root["animations"].is_object()) return;
    const json& animsJson = root["animations"];
    for (auto it = animsJson.begin(); it != animsJson.end(); ++it) {
        const std::string& key = it.key();
        const json& val = it.value();
        AnimAsset* target = nullptr;
        for (auto& a : assets) if (a->relPath == key) target = a.get();
        if (!target) { prj.orphans[key] = val; continue; }   // FBX が見つからない

        for (const json& jc : val.value("cues", json::array())) {
            std::string rel = jc.value("audio", "");
            auto cue = LoadCue(engine, PathToUtf8(prj.root / PathFromUtf8(rel)));
            if (!cue) { cue = MakeMissingCue(rel); ++missingAudio; }
            cue->relPath = rel;
            cue->startSec = jc.value("startSec", 0.0);
            cue->lane = jc.value("lane", 0);
            cue->volumeDb = jc.value("volumeDb", 0.0f);
            target->cues.push_back(std::move(cue));
        }
    }
    if (missingAudio > 0 || !prj.orphans.empty())
        warning = "見つからないファイル：音 " + std::to_string(missingAudio) + " 個、アニメ "
        + std::to_string(prj.orphans.size()) + " 個（配置データは残してあります）";
}

// ============================================================
//  シェーダー（GPU で動く小さなプログラム）
// ============================================================
static const char* kVertexShader = R"(
#version 330 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
uniform mat4 uModel, uView, uProj;
out vec3 vNormal;
void main() {
    vNormal = mat3(uModel) * aNormal;
    gl_Position = uProj * uView * uModel * vec4(aPos, 1.0);
}
)";

static const char* kFragmentShader = R"(
#version 330 core
in vec3 vNormal;
uniform vec3 uColor;
uniform int  uLit;      // 1 = ライティングする, 0 = 色そのまま
out vec4 FragColor;
void main() {
    if (uLit == 0) { FragColor = vec4(uColor, 1.0); return; }
    vec3  n = normalize(vNormal);
    vec3  L = normalize(vec3(0.4, 1.0, 0.6));     // 光の向き
    float d = max(dot(n, L), 0.0);
    FragColor = vec4(uColor * (0.35 + 0.65 * d), 1.0);
}
)";

static GLuint CompileShader(GLenum type, const char* src) {
    GLuint s = glCreateShader(type);
    glShaderSource(s, 1, &src, nullptr);
    glCompileShader(s);
    GLint ok = 0;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[1024];
        glGetShaderInfoLog(s, sizeof(log), nullptr, log);
        std::cout << "シェーダーのエラー: " << log << "\n";
    }
    return s;
}

static GLuint CreateProgram() {
    GLuint vs = CompileShader(GL_VERTEX_SHADER, kVertexShader);
    GLuint fs = CompileShader(GL_FRAGMENT_SHADER, kFragmentShader);
    GLuint prog = glCreateProgram();
    glAttachShader(prog, vs);
    glAttachShader(prog, fs);
    glLinkProgram(prog);
    glDeleteShader(vs);
    glDeleteShader(fs);
    return prog;
}

// ============================================================
//  main
// ============================================================
int main(int argc, char** argv)
{
    SetConsoleOutputCP(CP_UTF8);

    // ---- フレームレート（選べるようにする）----
    const int   fpsList[] = { 24, 30, 60, 120 };
    const char* fpsLabels[] = { "24 fps", "30 fps", "60 fps", "120 fps" };
    int fpsIndex = 1;   // 最初は 30fps

    // ---- サウンド ----
    ma_engine engine;
    if (ma_engine_init(nullptr, &engine) != MA_SUCCESS) {
        std::cout << "サウンドの初期化に失敗\n";
        return 1;
    }
    std::string statusText = "プロジェクトのフォルダをドロップしてください（空のフォルダなら新しく作ります）";

    // ---- ウィンドウ ----
    if (!glfwInit()) return 1;
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    GLFWwindow* window = glfwCreateWindow(1440, 900, "SoundMarker", nullptr, nullptr);
    if (!window) return 1;
    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);
    glfwSetDropCallback(window, OnDrop);   // ファイルのドロップを受け取る

    // ---- GLEW（ウィンドウを作った後に初期化する）----
    glewExperimental = GL_TRUE;
    if (glewInit() != GLEW_OK) {
        std::cout << "GLEW の初期化に失敗\n";
        return 1;
    }

    // ---- ImGui ----
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.Fonts->AddFontFromFileTTF("C:\\Windows\\Fonts\\meiryo.ttc", 18.0f,
        nullptr, io.Fonts->GetGlyphRangesJapanese());
    ImGui_ImplGlfw_InitForOpenGL(window, true);
    ImGui_ImplOpenGL3_Init("#version 330");

    GLuint program = CreateProgram();
    GLint locModel = glGetUniformLocation(program, "uModel");
    GLint locView = glGetUniformLocation(program, "uView");
    GLint locProj = glGetUniformLocation(program, "uProj");
    GLint locColor = glGetUniformLocation(program, "uColor");
    GLint locLit = glGetUniformLocation(program, "uLit");

    // ---- プロジェクトとアニメ素材 ----
    Project   prj;
    AssetList assets;
    int curIndex = -1;            // 選んでいる素材（-1 = なし）
    AnimAsset* cur = nullptr;     // assets[curIndex] の近道
    std::unique_ptr<Cue> preview; // サウンド一覧の試聴用

    // ---- カメラ・再生の状態 ----
    float yaw = 0.6f, pitch = 0.3f;
    float dist = 2.5f;
    bool   playing = false;
    double frame = 0.0;
    double appliedFrame = -1.0;   // 最後にポーズを計算したフレーム
    double lastTime = glfwGetTime();
    TimelineState tl;

    auto markDirty = [&]() { if (prj.open) prj.dirty = true; };

    auto stopPlayback = [&]() {
        playing = false;
        if (cur) StopAll(cur->cues);
        };

    // 一覧の i 番目を選ぶ
    auto selectAsset = [&](int i) {
        stopPlayback();
        curIndex = i;
        cur = (i >= 0 && i < (int)assets.size()) ? assets[i].get() : nullptr;
        frame = 0.0;
        appliedFrame = -1.0;
        tl.selected = nullptr;
        if (cur) {
            dist = cur->radius * 2.5f;
            // プロジェクトを開いていない時だけ、FBX のフレームレートに合わせる
            if (!prj.open)
                for (int k = 0; k < IM_ARRAYSIZE(fpsList); ++k)
                    if (std::abs(cur->fileFps - fpsList[k]) < 0.01) fpsIndex = k;
        }
        };

    auto clearAssets = [&]() {
        stopPlayback();
        cur = nullptr;
        curIndex = -1;
        tl.selected = nullptr;
        assets.clear();
        };

    // FBX を一覧に追加する（同じファイルが一覧にあれば、それを選ぶだけ）
    auto addAsset = [&](const std::string& p, const std::string& relPath) -> bool {
        for (int i = 0; i < (int)assets.size(); ++i)
            if (assets[i]->path == p) { selectAsset(i); return true; }
        std::string err;
        auto a = LoadAsset(p, err);
        if (!a) { statusText = FileNameOf(p) + " を読み込めません: " + err; return false; }
        a->relPath = relPath;
        assets.push_back(std::move(a));
        selectAsset((int)assets.size() - 1);
        return true;
        };

    // プロジェクトを開く（フォルダが空なら Animation / Audio を作る）
    auto openProject = [&](fs::path dir) {
        dir = dir.lexically_normal();
        if (dir.filename().empty()) dir = dir.parent_path();   // 末尾の「\」対策
        clearAssets();
        prj = Project();
        prj.open = true;
        prj.root = dir;
        prj.name = PathToUtf8(dir.filename());

        std::error_code ec;
        fs::create_directories(prj.AnimDir(), ec);
        fs::create_directories(prj.AudioDir(), ec);

        int failed = 0;
        for (const fs::path& f : ScanFiles(prj.AnimDir(), [](const std::string& e) { return e == "fbx"; })) {
            std::string err;
            auto a = LoadAsset(PathToUtf8(f), err);
            if (!a) { ++failed; continue; }
            a->relPath = GenericUtf8(f.lexically_relative(prj.root));
            assets.push_back(std::move(a));
        }
        RefreshAudioList(prj);

        int fpsVal = fpsList[fpsIndex];
        std::string warning;
        LoadProjectData(prj, assets, &engine, fpsVal, warning);
        for (int k = 0; k < IM_ARRAYSIZE(fpsList); ++k) if (fpsList[k] == fpsVal) fpsIndex = k;
        selectAsset(assets.empty() ? -1 : 0);

        statusText = "「" + prj.name + "」を開きました（アニメ " + std::to_string(assets.size())
            + " / 音 " + std::to_string(prj.audio.size()) + "）";
        if (failed > 0) statusText += "  読み込めない FBX: " + std::to_string(failed);
        if (!warning.empty()) statusText += "  " + warning;
        };

    auto saveProject = [&]() {
        if (!prj.open) { statusText = "保存するには、先にプロジェクトのフォルダを開いてください"; return; }
        std::string err;
        if (SaveProject(prj, assets, fpsList[fpsIndex], err))
            statusText = prj.name + ".smproj に保存しました";
        else
            statusText = "保存できませんでした: " + err;
        };

    // フォルダを読み直す（増えた FBX と音を一覧に足す）
    auto rescanProject = [&]() {
        if (!prj.open) return;
        int added = 0;
        for (const fs::path& f : ScanFiles(prj.AnimDir(), [](const std::string& e) { return e == "fbx"; })) {
            std::string rel = GenericUtf8(f.lexically_relative(prj.root));
            bool known = false;
            for (auto& a : assets) if (a->relPath == rel) known = true;
            if (known) continue;
            std::string err;
            auto a = LoadAsset(PathToUtf8(f), err);
            if (!a) continue;
            a->relPath = rel;
            // 前に見つからなかったアニメなら、残しておいた配置を戻す
            if (prj.orphans.contains(rel)) {
                for (const json& jc : prj.orphans[rel].value("cues", json::array())) {
                    std::string arel = jc.value("audio", "");
                    auto cue = LoadCue(&engine, PathToUtf8(prj.root / PathFromUtf8(arel)));
                    if (!cue) cue = MakeMissingCue(arel);
                    cue->relPath = arel;
                    cue->startSec = jc.value("startSec", 0.0);
                    cue->lane = jc.value("lane", 0);
                    cue->volumeDb = jc.value("volumeDb", 0.0f);
                    a->cues.push_back(std::move(cue));
                }
                prj.orphans.erase(rel);
            }
            assets.push_back(std::move(a));
            ++added;
        }
        RefreshAudioList(prj);
        if (!cur && !assets.empty()) selectAsset(0);
        statusText = "フォルダを読み直しました（追加したアニメ " + std::to_string(added)
            + "、音 " + std::to_string(prj.audio.size()) + "）";
        };

    // 音のキューを作る。プロジェクトを開いていれば Audio フォルダにコピーしてから使う
    auto makeCueFromFile = [&](const std::string& p) -> std::unique_ptr<Cue> {
        std::string usePath = p, rel;
        if (prj.open) {
            fs::path dst;
            std::string err;
            if (!CopyIntoFolder(PathFromUtf8(p), prj.AudioDir(), dst, err)) {
                statusText = FileNameOf(p) + " を Audio フォルダにコピーできません: " + err;
                return nullptr;
            }
            usePath = PathToUtf8(dst);
            rel = GenericUtf8(dst.lexically_relative(prj.root));
            RefreshAudioList(prj);
        }
        auto c = LoadCue(&engine, usePath);
        if (!c) { statusText = FileNameOf(p) + " を開けませんでした"; return nullptr; }
        c->relPath = rel;
        return c;
        };

    // ---- 保存していない時の確認 ----
    enum class Pending { None, Close, OpenProject };
    Pending pending = Pending::None;
    fs::path pendingDir;
    bool openSaveDialog = false;
    bool allowClose = false;

    auto requestOpenProject = [&](const fs::path& dir) {
        if (prj.dirty) { pending = Pending::OpenProject; pendingDir = dir; openSaveDialog = true; }
        else openProject(dir);
        };

    // 起動時：フォルダを渡されたらプロジェクトとして開く。なければ test.fbx をお試しで開く
    {
        std::string first = (argc > 1) ? argv[1] : "test.fbx";
        std::error_code ec;
        if (fs::is_directory(PathFromUtf8(first), ec)) {
            openProject(PathFromUtf8(first));
        }
        else if (addAsset(first, "")) {
            if (auto c = LoadCue(&engine, "test.wav")) {
                c->startSec = 18.0 / fpsList[fpsIndex];
                cur->cues.push_back(std::move(c));
            }
            statusText = "お試しモード（保存はできません）。プロジェクトのフォルダをドロップすると切り替わります";
        }
    }

    std::string windowTitle;
    while (true)
    {
        // ---- 閉じる時：保存していなければ確認する ----
        if (glfwWindowShouldClose(window)) {
            if (prj.dirty && !allowClose) {
                glfwSetWindowShouldClose(window, GLFW_FALSE);
                pending = Pending::Close;
                openSaveDialog = true;
            }
            else {
                break;
            }
        }
        glfwPollEvents();

        // ウィンドウのタイトル（保存していない変更があれば「*」）
        std::string title = prj.open ? "SoundMarker - " + prj.name + (prj.dirty ? " *" : "") : "SoundMarker";
        if (title != windowTitle) { glfwSetWindowTitle(window, title.c_str()); windowTitle = title; }

        // 今のフレームレートと総フレーム数
        double fps = fpsList[fpsIndex];
        int totalFrames = cur ? (int)std::round(cur->durationSec * fps) : 0;

        // 再生開始：再生位置にかかっている音は、途中から鳴らす
        auto startPlayback = [&]() {
            if (!cur) return;
            if (frame >= totalFrames) frame = 0.0;
            playing = true;
            for (auto& c : cur->cues) {
                double s = c->startSec * fps, e = s + c->lengthSec * fps;
                if (frame >= s && frame < e) PlayCueFrom(*c, (frame - s) / fps);
            }
            };

        // ---- ドロップされたファイル ----
        //   フォルダ / .smproj → プロジェクトを開く
        //   FBX → アニメに追加（プロジェクトなら Animation にコピー）
        //   音 → 今の再生位置に置く（プロジェクトなら Audio にコピー）
        if (!g_droppedFiles.empty()) {
            std::vector<std::string> files;
            files.swap(g_droppedFiles);
            for (const std::string& p : files) {
                std::error_code ec;
                fs::path fp = PathFromUtf8(p);
                if (fs::is_directory(fp, ec)) { requestOpenProject(fp); files.clear(); break; }
                if (LowerExt(p) == "smproj") { requestOpenProject(fp.parent_path()); files.clear(); break; }
            }
            for (const std::string& p : files) {
                if (LowerExt(p) != "fbx") continue;
                if (prj.open) {
                    fs::path dst;
                    std::string err;
                    if (!CopyIntoFolder(PathFromUtf8(p), prj.AnimDir(), dst, err)) {
                        statusText = FileNameOf(p) + " を Animation フォルダにコピーできません: " + err;
                        continue;
                    }
                    if (addAsset(PathToUtf8(dst), GenericUtf8(dst.lexically_relative(prj.root)))) {
                        statusText = FileNameOf(p) + " を Animation フォルダに追加しました";
                        markDirty();
                    }
                }
                else if (addAsset(p, "")) {
                    statusText = FileNameOf(p) + " を読み込みました";
                }
            }
            fps = fpsList[fpsIndex];
            totalFrames = cur ? (int)std::round(cur->durationSec * fps) : 0;
            for (const std::string& p : files) {
                std::string ext = LowerExt(p);
                if (ext == "fbx") continue;
                if (!IsAudioExt(ext)) {
                    statusText = FileNameOf(p) + " は読み込めません（フォルダ / FBX / WAV / MP3 / FLAC に対応）";
                    continue;
                }
                if (!cur) { statusText = "先に FBX を読み込んでください"; continue; }
                auto c = makeCueFromFile(p);
                if (!c) continue;
                double f = tl.snap ? std::round(frame) : frame;
                c->startSec = f / fps;
                c->lane = FindFreeLane(cur->cues, c->startSec, c->lengthSec);
                statusText = c->name + " を " + std::to_string((int)f) + "F に追加しました";
                tl.selected = c.get();
                cur->cues.push_back(std::move(c));
                markDirty();
            }
        }

        // ---- 時間を進める ----
        double now = glfwGetTime();
        double dt = now - lastTime;
        lastTime = now;
        if (playing && cur) {
            double prevFrame = frame;
            frame += dt * fps;
            if (frame > totalFrames) frame = 0.0;                 // ループ
            for (auto& c : cur->cues)
                if (Crossed(prevFrame, frame, c->startSec * fps)) PlayCueFrom(*c, 0.0);
        }
        if (cur)
            for (auto& c : cur->cues)
                if (c->loaded) ma_sound_set_volume(&c->sound, ma_volume_db_to_linear(c->volumeDb));

        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();

        // ---- 画面の割り付け：左 = アニメとサウンド、右 = 音の設定、下 = タイムライン、真ん中 = 3D ----
        const float tlHeight = std::max(260.0f, io.DisplaySize.y * 0.38f);
        const float leftW = 300.0f;
        const float rightW = 340.0f;
        const float sideH = io.DisplaySize.y - tlHeight;
        const float animH = std::floor(sideH * 0.45f);
        const ImGuiWindowFlags fixedFlags =
            ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoCollapse;

        // ---- プロジェクトとアニメ一覧 ----
        ImGui::SetNextWindowPos(ImVec2(0, 0), ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(leftW, animH), ImGuiCond_Always);
        ImGui::Begin("アニメ", nullptr, fixedFlags);
        if (prj.open) {
            ImGui::Text("%s%s", prj.name.c_str(), prj.dirty ? " *" : "");
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", PathToUtf8(prj.root).c_str());
            if (ImGui::Button("保存 (Ctrl+S)")) saveProject();
            ImGui::SameLine();
            if (ImGui::Button("読み直す")) rescanProject();
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Animation / Audio フォルダに増えたファイルを読み込みます");
        }
        else {
            ImGui::TextDisabled("お試しモード（保存できません）");
            ImGui::TextWrapped("プロジェクトのフォルダをドロップしてください。");
        }
        ImGui::Separator();

        int removeIndex = -1;
        float tableH = prj.open ? 0.0f : -ImGui::GetFrameHeightWithSpacing();
        if (ImGui::BeginTable("assets", 3, ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY, ImVec2(0, tableH))) {
            ImGui::TableSetupColumn("名前", ImGuiTableColumnFlags_WidthStretch);
            ImGui::TableSetupColumn("長さ", ImGuiTableColumnFlags_WidthFixed, 60);
            ImGui::TableSetupColumn("音", ImGuiTableColumnFlags_WidthFixed, 40);
            ImGui::TableSetupScrollFreeze(0, 1);   // 見出しはスクロールしても残す
            ImGui::TableHeadersRow();
            for (int i = 0; i < (int)assets.size(); ++i) {
                AnimAsset& a = *assets[i];
                ImGui::TableNextRow();
                ImGui::TableNextColumn();
                ImGui::PushID(i);
                // 行全体をクリックで選べるようにする
                if (ImGui::Selectable(a.name.c_str(), i == curIndex, ImGuiSelectableFlags_SpanAllColumns))
                    if (i != curIndex) selectAsset(i);
                if (ImGui::IsItemHovered())
                    ImGui::SetTooltip("%s\nアニメ: %s", a.relPath.empty() ? a.path.c_str() : a.relPath.c_str(),
                        a.animName.c_str());
                ImGui::PopID();
                ImGui::TableNextColumn();
                ImGui::Text("%d F", (int)std::round(a.durationSec * fps));
                ImGui::TableNextColumn();
                ImGui::Text("%d", (int)a.cues.size());
            }
            ImGui::EndTable();
        }
        // お試しモードの時だけ「外す」を出す（プロジェクトでは Animation フォルダの中身がそのまま一覧）
        if (!prj.open) {
            ImGui::BeginDisabled(!cur);
            if (ImGui::Button("一覧から外す")) removeIndex = curIndex;
            ImGui::EndDisabled();
        }
        ImGui::End();

        if (removeIndex >= 0) {
            stopPlayback();
            cur = nullptr;            // 消す前に手放す
            curIndex = -1;
            assets.erase(assets.begin() + removeIndex);
            selectAsset(std::min(removeIndex, (int)assets.size() - 1));
        }

        // ---- サウンド一覧（Audio フォルダの中身）----
        ImGui::SetNextWindowPos(ImVec2(0, animH), ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(leftW, sideH - animH), ImGuiCond_Always);
        ImGui::Begin("サウンド", nullptr, fixedFlags);
        if (!prj.open) {
            ImGui::TextWrapped("プロジェクトを開くと、Audio フォルダの音がここに並びます。");
        }
        else if (prj.audio.empty()) {
            ImGui::TextWrapped("Audio フォルダに音がありません。音ファイルをウィンドウにドロップすると、Audio フォルダにコピーして使えます。");
        }
        else {
            ImGui::TextDisabled("タイムラインへドラッグして配置");
            std::string lastFolder = "\x01";
            for (int i = 0; i < (int)prj.audio.size(); ++i) {
                const AudioEntry& e = prj.audio[i];
                if (e.folder != lastFolder) {               // フォルダが変わったら見出し
                    ImGui::SeparatorText(e.folder.empty() ? "Audio" : e.folder.c_str());
                    lastFolder = e.folder;
                }
                ImGui::PushID(i);
                if (ImGui::SmallButton(">")) {                // 試聴
                    if (preview) ma_sound_stop(&preview->sound);
                    preview = LoadCue(&engine, e.absPath);
                    if (preview) PlayCueFrom(*preview, 0.0);
                }
                ImGui::SameLine();
                ImGui::Selectable(e.name.c_str());
                if (ImGui::BeginDragDropSource()) {
                    ImGui::SetDragDropPayload("SM_AUDIO", &i, sizeof(int));
                    ImGui::Text("%s", e.name.c_str());
                    ImGui::EndDragDropSource();
                }
                ImGui::PopID();
            }
        }
        ImGui::End();

        fps = fpsList[fpsIndex];
        totalFrames = cur ? (int)std::round(cur->durationSec * fps) : 0;

        // ---- キーボード操作（文字入力中は無効）----
        if (!io.WantTextInput) {
            if (io.KeyCtrl && ImGui::IsKeyPressed(ImGuiKey_S, false)) saveProject();
            if (cur) {
                if (ImGui::IsKeyPressed(ImGuiKey_Space, false)) { if (playing) stopPlayback(); else startPlayback(); }
                if (ImGui::IsKeyPressed(ImGuiKey_LeftArrow)) { stopPlayback(); frame = std::max(0.0, std::floor(frame) - 1); }
                if (ImGui::IsKeyPressed(ImGuiKey_RightArrow)) { stopPlayback(); frame = std::min((double)totalFrames, std::floor(frame) + 1); }
                if (ImGui::IsKeyPressed(ImGuiKey_Delete) && tl.selected) {
                    Cue* target = tl.selected;
                    tl.selected = nullptr;
                    cur->cues.erase(std::remove_if(cur->cues.begin(), cur->cues.end(),
                        [&](const std::unique_ptr<Cue>& c) { return c.get() == target; }), cur->cues.end());
                    markDirty();
                }
            }
        }

        // ---- タイムライン（画面の下に固定）----
        ImGui::SetNextWindowPos(ImVec2(0, sideH), ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(io.DisplaySize.x, tlHeight), ImGuiCond_Always);
        ImGui::Begin("タイムライン", nullptr, fixedFlags);

        // 再生の操作（1 行目）
        ImGui::BeginDisabled(!cur);
        if (ImGui::Button(playing ? "  停止  " : "  再生  ")) { if (playing) stopPlayback(); else startPlayback(); }
        ImGui::SameLine();
        if (ImGui::Button("< 1F")) { stopPlayback(); frame = std::max(0.0, std::floor(frame) - 1); }
        ImGui::SameLine();
        if (ImGui::Button("1F >")) { stopPlayback(); frame = std::min((double)totalFrames, std::floor(frame) + 1); }
        ImGui::EndDisabled();
        ImGui::SameLine();
        ImGui::Text("%3d / %d F  (%.3f 秒)", (int)frame, totalFrames, frame / fps);
        ImGui::SameLine(0, 24);
        ImGui::SetNextItemWidth(100);
        int prevFpsIndex = fpsIndex;
        if (ImGui::Combo("FPS", &fpsIndex, fpsLabels, IM_ARRAYSIZE(fpsLabels))) {
            // 同じ「時刻」のまま、フレーム番号だけ新しい fps に換算する
            frame = std::round(frame / fpsList[prevFpsIndex] * fpsList[fpsIndex]);
            fps = fpsList[fpsIndex];
            totalFrames = cur ? (int)std::round(cur->durationSec * fps) : 0;
            appliedFrame = -1.0;   // ポーズを計算し直す
            markDirty();
        }
        ImGui::SameLine(0, 24);
        ImGui::TextDisabled("Space 再生/停止   左右キー 1F 送り   Delete 削除   Ctrl+ホイール ズーム");

        // 表示の設定（2 行目）
        ImGui::Checkbox("フレームに吸着", &tl.snap);
        ImGui::SameLine();
        ImGui::SetNextItemWidth(160);
        ImGui::SliderFloat("ズーム", &tl.pxPerFrame, 2.0f, 80.0f, "%.0f px/F");
        ImGui::SameLine();
        ImGui::TextDisabled("%s", statusText.c_str());
        if (cur) {
            bool scrubbed = false, changed = false;
            TimelineDrop drop;
            DrawTimeline(cur->cues, tl, frame, fps, totalFrames, scrubbed, changed, drop);
            if (scrubbed && playing) stopPlayback();
            if (changed) markDirty();

            // サウンド一覧から落とされた音を置く
            if (drop.dropped && drop.audioIndex >= 0 && drop.audioIndex < (int)prj.audio.size()) {
                const AudioEntry& e = prj.audio[drop.audioIndex];
                if (auto c = LoadCue(&engine, e.absPath)) {
                    c->relPath = e.relPath;
                    c->startSec = drop.frame / fps;
                    c->lane = drop.lane;
                    statusText = c->name + " を " + std::to_string((int)drop.frame) + "F に置きました";
                    tl.selected = c.get();
                    cur->cues.push_back(std::move(c));
                    markDirty();
                }
                else {
                    statusText = e.name + " を開けませんでした";
                }
            }
        }
        ImGui::End();

        // ---- 選択中の音の設定 ----
        ImGui::SetNextWindowPos(ImVec2(io.DisplaySize.x - rightW, 0), ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(rightW, sideH), ImGuiCond_Always);
        ImGui::Begin("音の設定", nullptr, fixedFlags);
        if (Cue* c = tl.selected; c && cur) {
            ImGui::TextWrapped("%s", c->name.c_str());
            if (!c->relPath.empty()) ImGui::TextDisabled("%s", c->relPath.c_str());
            ImGui::TextDisabled("長さ %.2f 秒（%.1f F）", c->lengthSec, c->lengthSec * fps);

            if (tl.snap) {
                int sf = (int)std::lround(c->startSec * fps);
                if (ImGui::InputInt("開始フレーム", &sf)) { c->startSec = std::max(0, sf) / fps; markDirty(); }
            }
            else {
                float sf = (float)(c->startSec * fps);
                if (ImGui::DragFloat("開始フレーム", &sf, 0.05f, 0.0f, 100000.0f, "%.2f")) {
                    c->startSec = std::max(0.0f, sf) / fps;
                    markDirty();
                }
            }
            if (ImGui::SliderFloat("音量", &c->volumeDb, -40.0f, 0.0f, "%.1f dB")) markDirty();
            if (ImGui::InputInt("トラック", &c->lane)) { c->lane = std::max(0, c->lane); markDirty(); }

            if (ImGui::Button("試聴")) PlayCueFrom(*c, 0.0);
            ImGui::SameLine();
            if (ImGui::Button("今のフレームへ移動")) {
                c->startSec = (tl.snap ? std::round(frame) : frame) / fps;
                markDirty();
            }
            ImGui::SameLine();
            if (ImGui::Button("削除")) {
                Cue* target = c;
                tl.selected = nullptr;
                cur->cues.erase(std::remove_if(cur->cues.begin(), cur->cues.end(),
                    [&](const std::unique_ptr<Cue>& u) { return u.get() == target; }), cur->cues.end());
                markDirty();
            }
        }
        else {
            ImGui::TextWrapped("タイムラインの音をクリックすると、ここで設定できます。");
            ImGui::Spacing();
            ImGui::TextWrapped("左のサウンド一覧からタイムラインへドラッグするか、音ファイルをウィンドウにドロップすると追加できます。");
        }
        ImGui::End();

        // ---- 保存の確認ダイアログ ----
        if (openSaveDialog) { ImGui::OpenPopup("保存の確認"); openSaveDialog = false; }
        ImGui::SetNextWindowPos(ImVec2(io.DisplaySize.x * 0.5f, io.DisplaySize.y * 0.4f), ImGuiCond_Always, ImVec2(0.5f, 0.5f));
        if (ImGui::BeginPopupModal("保存の確認", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
            ImGui::Text("「%s」に保存していない変更があります。", prj.name.c_str());
            ImGui::Spacing();
            bool done = false, proceed = false;
            if (ImGui::Button("保存する")) { saveProject(); proceed = !prj.dirty; done = true; }
            ImGui::SameLine();
            if (ImGui::Button("保存しない")) { prj.dirty = false; proceed = true; done = true; }
            ImGui::SameLine();
            if (ImGui::Button("キャンセル")) { done = true; }
            if (done) {
                ImGui::CloseCurrentPopup();
                if (proceed && pending == Pending::Close) { allowClose = true; glfwSetWindowShouldClose(window, GLFW_TRUE); }
                if (proceed && pending == Pending::OpenProject) openProject(pendingDir);
                pending = Pending::None;
            }
            ImGui::EndPopup();
        }

        // ---- カメラ操作（パネルの上では反応しない）----
        if (!io.WantCaptureMouse) {
            if (ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
                yaw -= io.MouseDelta.x * 0.01f;
                pitch += io.MouseDelta.y * 0.01f;
                pitch = std::clamp(pitch, -1.5f, 1.5f);
            }
            if (io.MouseWheel != 0.0f)
                dist *= std::pow(0.9f, io.MouseWheel);
        }

        // ---- 今のフレームのポーズにする（フレームが変わった時だけ計算）----
        if (cur && cur->anim && frame != appliedFrame) {
            ApplyPose(cur->scene, cur->anim, cur->channels, frame / fps, cur->meshes);
            appliedFrame = frame;
        }

        // ---- 3D 描画（パネルに隠れない真ん中だけ）----
        int w, h;
        glfwGetFramebufferSize(window, &w, &h);
        glViewport(0, 0, w, h);
        glClearColor(0.16f, 0.18f, 0.21f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        glEnable(GL_DEPTH_TEST);

        const ImVec2 sc = io.DisplayFramebufferScale;          // 画面の拡大率（高 DPI 用）
        int viewX = (int)(leftW * sc.x);
        int viewY = (int)(tlHeight * sc.y);
        int viewW = w - (int)((leftW + rightW) * sc.x);
        int viewH = h - viewY;
        if (cur && viewW > 0 && viewH > 0) {
            glViewport(viewX, viewY, viewW, viewH);   // OpenGL は左下が原点

            glm::vec3 eye = cur->center + dist * glm::vec3(
                std::cos(pitch) * std::sin(yaw),
                std::sin(pitch),
                std::cos(pitch) * std::cos(yaw));
            glm::mat4 view = glm::lookAt(eye, cur->center, glm::vec3(0, 1, 0));
            glm::mat4 proj = glm::perspective(glm::radians(45.0f), (float)viewW / viewH,
                cur->radius * 0.01f, cur->radius * 100.0f);

            glUseProgram(program);
            glUniformMatrix4fv(locView, 1, GL_FALSE, glm::value_ptr(view));
            glUniformMatrix4fv(locProj, 1, GL_FALSE, glm::value_ptr(proj));

            // 床
            glUniform1i(locLit, 0);
            glUniform3f(locColor, 0.35f, 0.38f, 0.42f);
            glUniformMatrix4fv(locModel, 1, GL_FALSE, glm::value_ptr(cur->grid.model));
            glBindVertexArray(cur->grid.vao);
            glDrawElements(cur->grid.mode, cur->grid.indexCount, GL_UNSIGNED_INT, nullptr);

            // モデル
            glUniform1i(locLit, 1);
            glUniform3f(locColor, 0.75f, 0.78f, 0.82f);
            for (const AnimMesh& m : cur->meshes) {
                glUniformMatrix4fv(locModel, 1, GL_FALSE, glm::value_ptr(m.gpu.model));
                glBindVertexArray(m.gpu.vao);
                glDrawElements(m.gpu.mode, m.gpu.indexCount, GL_UNSIGNED_INT, nullptr);
            }
            glBindVertexArray(0);
        }

        // ---- UI を一番上に描く ----
        ImGui::Render();
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
        glfwSwapBuffers(window);
    }

    preview.reset();
    assets.clear();               // 音と GPU のデータを先に片付けてから
    ma_engine_uninit(&engine);    // エンジンを止める

    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
    glfwDestroyWindow(window);
    glfwTerminate();
    return 0;
}