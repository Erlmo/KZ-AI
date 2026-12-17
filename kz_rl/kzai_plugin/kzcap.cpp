// kzcap.exe —— 同时录"系统声音"和"屏幕缩略图"，两者用同一个高精度时钟（QPC）打时间戳，供 demo2video.py 把声音和画面对齐。
//   声音：WASAPI 回环录制默认播放设备（不需要"立体声混音"）；同时播放一路静音，保证没声音时也有连续数据。
//   画面：DXGI 桌面复制，每帧在显卡上缩成 32x18 灰度缩略图（只用于对齐，不进最终视频）。
// 用法：kzcap.exe <输出前缀> <秒数>
//   输出 <前缀>.wav（16 位 PCM）、<前缀>_audio.txt（第一个采样的 QPC 时间，单位 100ns）、
//        <前缀>_frames.bin（每帧：int64 QPC 时间(100ns) + 32*18 字节灰度）
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <audioclient.h>
#include <mmdeviceapi.h>
#include <d3d11.h>
#include <dxgi1_2.h>
#include <atomic>
#include <cstdio>
#include <cstdint>
#include <string>
#include <thread>
#include <vector>
#pragma comment(lib, "ole32.lib")
#pragma comment(lib, "d3d11.lib")
#pragma comment(lib, "dxgi.lib")

static std::atomic<bool> g_stop{false};
static const int TW = 32, TH = 18;

static int64_t qpc100ns() {
    static LARGE_INTEGER f = [] { LARGE_INTEGER x; QueryPerformanceFrequency(&x); return x; }();
    LARGE_INTEGER c; QueryPerformanceCounter(&c);
    return (int64_t)((double)c.QuadPart * 1e7 / (double)f.QuadPart);
}

// ---------------- 声音
static void audio_thread(std::string prefix) {
    CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    IMMDeviceEnumerator *en = nullptr; IMMDevice *dev = nullptr;
    CoCreateInstance(__uuidof(MMDeviceEnumerator), nullptr, CLSCTX_ALL, __uuidof(IMMDeviceEnumerator), (void **)&en);
    if (!en || FAILED(en->GetDefaultAudioEndpoint(eRender, eConsole, &dev))) { fprintf(stderr, "no audio device\n"); return; }
    IAudioClient *cap = nullptr, *ren = nullptr;
    dev->Activate(__uuidof(IAudioClient), CLSCTX_ALL, nullptr, (void **)&cap);
    dev->Activate(__uuidof(IAudioClient), CLSCTX_ALL, nullptr, (void **)&ren);
    WAVEFORMATEX *wf = nullptr; cap->GetMixFormat(&wf);
    // 静音播放流：让回环一直有数据
    ren->Initialize(AUDCLNT_SHAREMODE_SHARED, 0, 10000000, 0, wf, nullptr);
    IAudioRenderClient *rc = nullptr; ren->GetService(__uuidof(IAudioRenderClient), (void **)&rc);
    UINT32 rbuf = 0; ren->GetBufferSize(&rbuf);
    BYTE *p; if (SUCCEEDED(rc->GetBuffer(rbuf, &p))) rc->ReleaseBuffer(rbuf, AUDCLNT_BUFFERFLAGS_SILENT);
    ren->Start();
    cap->Initialize(AUDCLNT_SHAREMODE_SHARED, AUDCLNT_STREAMFLAGS_LOOPBACK, 10000000, 0, wf, nullptr);
    IAudioCaptureClient *cc = nullptr; cap->GetService(__uuidof(IAudioCaptureClient), (void **)&cc);
    bool is_float = wf->wFormatTag == WAVE_FORMAT_IEEE_FLOAT ||
                    (wf->wFormatTag == WAVE_FORMAT_EXTENSIBLE && ((WAVEFORMATEXTENSIBLE *)wf)->SubFormat == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT);
    int ch = wf->nChannels, rate = wf->nSamplesPerSec, bits = wf->wBitsPerSample;
    FILE *out = fopen((prefix + ".wav").c_str(), "wb");
    // WAV 头（结束时补长度）
    struct { char riff[4]; uint32_t size; char wave[4]; char fmt[4]; uint32_t fl; uint16_t tag, ch; uint32_t rate, br; uint16_t ba, bits; char data[4]; uint32_t dl; }
    hdr = {{'R', 'I', 'F', 'F'}, 0, {'W', 'A', 'V', 'E'}, {'f', 'm', 't', ' '}, 16, 1, (uint16_t)ch, (uint32_t)rate, (uint32_t)(rate * ch * 2), (uint16_t)(ch * 2), 16, {'d', 'a', 't', 'a'}, 0};
    fwrite(&hdr, sizeof(hdr), 1, out);
    cap->Start();
    int64_t first_qpc = -1; uint64_t written = 0;
    std::vector<int16_t> buf;
    // 渲染端持续补静音
    while (!g_stop) {
        UINT32 pad = 0; ren->GetCurrentPadding(&pad);
        UINT32 room = rbuf - pad;
        if (room && SUCCEEDED(rc->GetBuffer(room, &p))) rc->ReleaseBuffer(room, AUDCLNT_BUFFERFLAGS_SILENT);
        UINT32 n = 0;
        while (SUCCEEDED(cc->GetNextPacketSize(&n)) && n) {
            BYTE *d; UINT32 frames; DWORD flags; UINT64 devpos, qpos;
            if (FAILED(cc->GetBuffer(&d, &frames, &flags, &devpos, &qpos))) break;
            if (first_qpc < 0) first_qpc = (int64_t)qpos;  // 这个包第一个采样的 QPC 时间（100ns）
            // 按时间戳补上丢失的采样，保证时间轴连续
            int64_t expect = first_qpc + (int64_t)(written * 10000000ull / rate);
            int64_t gap = ((int64_t)qpos - expect) * rate / 10000000;
            if (gap > rate / 100) { buf.assign((size_t)gap * ch, 0); fwrite(buf.data(), 2, buf.size(), out); written += gap; }
            buf.resize((size_t)frames * ch);
            for (UINT32 i = 0; i < frames * ch; ++i) {
                float v = 0;
                if (!(flags & AUDCLNT_BUFFERFLAGS_SILENT)) {
                    if (is_float && bits == 32) v = ((float *)d)[i];
                    else if (bits == 16) v = ((int16_t *)d)[i] / 32768.0f;
                    else if (bits == 32) v = ((int32_t *)d)[i] / 2147483648.0f;
                }
                v = v > 1 ? 1 : (v < -1 ? -1 : v);
                buf[i] = (int16_t)(v * 32767);
            }
            fwrite(buf.data(), 2, buf.size(), out);
            written += frames;
            cc->ReleaseBuffer(frames);
        }
        Sleep(5);
    }
    cap->Stop(); ren->Stop();
    uint32_t dl = (uint32_t)(written * ch * 2);
    fseek(out, 4, SEEK_SET); uint32_t rs = dl + 36; fwrite(&rs, 4, 1, out);
    fseek(out, 40, SEEK_SET); fwrite(&dl, 4, 1, out);
    fclose(out);
    FILE *t = fopen((prefix + "_audio.txt").c_str(), "w");
    fprintf(t, "%lld %d %d\n", (long long)first_qpc, rate, ch);
    fclose(t);
    fprintf(stderr, "audio: %llu samples @ %d Hz, %d ch\n", (unsigned long long)written, rate, ch);
}

// ---------------- 画面缩略图
static void video_thread(std::string prefix) {
    ID3D11Device *dev = nullptr; ID3D11DeviceContext *ctx = nullptr;
    IDXGIFactory1 *fac = nullptr; CreateDXGIFactory1(__uuidof(IDXGIFactory1), (void **)&fac);
    IDXGIAdapter1 *ad = nullptr; IDXGIOutput *out = nullptr;
    // 找到主显示器所在的显卡
    for (UINT a = 0; !out && fac->EnumAdapters1(a, &ad) != DXGI_ERROR_NOT_FOUND; ++a) {
        IDXGIOutput *o = nullptr;
        for (UINT k = 0; ad->EnumOutputs(k, &o) != DXGI_ERROR_NOT_FOUND; ++k) {
            DXGI_OUTPUT_DESC od; o->GetDesc(&od);
            if (od.DesktopCoordinates.left == 0 && od.DesktopCoordinates.top == 0) { out = o; break; }
            o->Release();
        }
        if (!out) ad->Release();
    }
    if (!out) { fprintf(stderr, "no output\n"); return; }
    D3D11CreateDevice(ad, D3D_DRIVER_TYPE_UNKNOWN, nullptr, 0, nullptr, 0, D3D11_SDK_VERSION, &dev, nullptr, &ctx);
    IDXGIOutput1 *o1 = nullptr; out->QueryInterface(__uuidof(IDXGIOutput1), (void **)&o1);
    IDXGIOutputDuplication *dup = nullptr;
    FILE *f = fopen((prefix + "_frames.bin").c_str(), "wb");
    ID3D11Texture2D *mip = nullptr, *stage = nullptr; ID3D11ShaderResourceView *srv = nullptr;
    UINT mips = 0, W = 0, H = 0, lvl = 0;
    std::vector<uint8_t> thumb(TW * TH);
    while (!g_stop) {
        if (!dup) {
            if (FAILED(o1->DuplicateOutput(dev, &dup))) { Sleep(100); continue; }
        }
        DXGI_OUTDUPL_FRAME_INFO fi; IDXGIResource *res = nullptr;
        HRESULT hr = dup->AcquireNextFrame(100, &fi, &res);
        if (hr == DXGI_ERROR_WAIT_TIMEOUT) continue;
        if (FAILED(hr)) { dup->Release(); dup = nullptr; continue; }  // 全屏切换等：重新建立
        if (fi.LastPresentTime.QuadPart) {
            ID3D11Texture2D *tex = nullptr; res->QueryInterface(__uuidof(ID3D11Texture2D), (void **)&tex);
            D3D11_TEXTURE2D_DESC d; tex->GetDesc(&d);
            if (!mip || d.Width != W || d.Height != H) {
                if (mip) { mip->Release(); srv->Release(); stage->Release(); }
                W = d.Width; H = d.Height;
                D3D11_TEXTURE2D_DESC m = d;
                m.MipLevels = 0; m.ArraySize = 1; m.Usage = D3D11_USAGE_DEFAULT; m.CPUAccessFlags = 0;
                m.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET; m.MiscFlags = D3D11_RESOURCE_MISC_GENERATE_MIPS;
                dev->CreateTexture2D(&m, nullptr, &mip);
                mip->GetDesc(&m); mips = m.MipLevels;
                dev->CreateShaderResourceView(mip, nullptr, &srv);
                lvl = 0; while (lvl + 1 < mips && (W >> (lvl + 1)) >= TW && (H >> (lvl + 1)) >= TH) ++lvl;  // 最小但不小于 32x18 的一级
                D3D11_TEXTURE2D_DESC s = {};
                s.Width = max(1u, W >> lvl); s.Height = max(1u, H >> lvl); s.MipLevels = 1; s.ArraySize = 1; s.Format = d.Format;
                s.SampleDesc.Count = 1; s.Usage = D3D11_USAGE_STAGING; s.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
                dev->CreateTexture2D(&s, nullptr, &stage);
            }
            ctx->CopySubresourceRegion(mip, 0, 0, 0, 0, tex, 0, nullptr);
            ctx->GenerateMips(srv);
            ctx->CopySubresourceRegion(stage, 0, 0, 0, 0, mip, lvl, nullptr);
            D3D11_MAPPED_SUBRESOURCE mp;
            if (SUCCEEDED(ctx->Map(stage, 0, D3D11_MAP_READ, 0, &mp))) {
                UINT sw = max(1u, W >> lvl), sh = max(1u, H >> lvl);
                for (int y = 0; y < TH; ++y)
                    for (int x = 0; x < TW; ++x) {
                        const uint8_t *px = (const uint8_t *)mp.pData + (size_t)(y * sh / TH) * mp.RowPitch + (size_t)(x * sw / TW) * 4;
                        thumb[y * TW + x] = (uint8_t)((px[0] * 29 + px[1] * 150 + px[2] * 77) >> 8);  // BGRA → 灰度
                    }
                ctx->Unmap(stage, 0);
                LARGE_INTEGER fq; QueryPerformanceFrequency(&fq);
                int64_t t = (int64_t)((double)fi.LastPresentTime.QuadPart * 1e7 / (double)fq.QuadPart);
                fwrite(&t, 8, 1, f); fwrite(thumb.data(), 1, thumb.size(), f);
            }
            tex->Release();
        }
        res->Release();
        dup->ReleaseFrame();
    }
    fclose(f);
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: kzcap <prefix> <seconds>\n"); return 1; }
    std::string prefix = argv[1];
    double secs = atof(argv[2]);
    std::thread ta(audio_thread, prefix), tv(video_thread, prefix);
    int64_t end = qpc100ns() + (int64_t)(secs * 1e7);
    while (qpc100ns() < end) Sleep(20);
    g_stop = true;
    ta.join(); tv.join();
    return 0;
}
