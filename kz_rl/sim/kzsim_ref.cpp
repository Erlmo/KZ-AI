// kzsim_ref.cpp — 对拍用的 CPU 参考版：原样包含 kzsim.cpp（物理完全不变），只多导出读写玩家原始状态的函数。
// 编译到新文件名（不碰 kzsim.dll / libkzsim.so）：
//   Windows: g++ -O2 -std=c++17 -fopenmp -shared -static -o <临时目录>/kzsim_ref.dll sim/kzsim_ref.cpp
//   Linux:   g++ -O2 -std=c++17 -fopenmp -shared -fPIC -o sim/libkzsim_ref.so sim/kzsim_ref.cpp
#include "kzsim.cpp"

static_assert(sizeof(Player) == 49 * 4, "Player 字段数变了：kzsim_gpu.cu / kzsim_gpu.py 要一起改");
static_assert(sizeof(DoorState) == 3 * 4, "DoorState");

EXPORT int sim_raw_player_words() { return (int)(sizeof(Player) / 4); }
EXPORT int sim_raw_nslot(void* h) { Sim& s = *(Sim*)h; return s.map->n_doors + (int)s.map->breaks.size(); }
EXPORT int sim_raw_ndoors(void* h) { return ((Sim*)h)->map->n_doors; }

// 所有玩家：pl n*49 字，doors n*nslot*3 字，act n*ndoors（活动门列表，按 vector 顺序），nact n
EXPORT void sim_raw_get_all(void* h, int* pl, int* doors, int* act, int* nact) {
    Sim& sim = *(Sim*)h;
    const int n = (int)sim.pl.size(), ns = sim.map->n_doors + (int)sim.map->breaks.size(), nd = sim.map->n_doors;
    for (int i = 0; i < n; ++i) {
        std::memcpy(pl + (size_t)i * 49, &sim.pl[i], sizeof(Player));
        if (ns) std::memcpy(doors + (size_t)i * ns * 3, sim.doors[i].data(), sizeof(DoorState) * ns);
        const auto& a = sim.active_doors[i];
        nact[i] = (int)a.size();
        for (int k = 0; k < (int)a.size() && k < nd; ++k) act[(size_t)i * (nd > 0 ? nd : 1) + k] = a[k];
    }
}

EXPORT void sim_raw_set(void* h, int i, const int* pl, const int* doors, const int* act, int nact) {
    Sim& sim = *(Sim*)h;
    const int ns = sim.map->n_doors + (int)sim.map->breaks.size();
    std::memcpy(&sim.pl[i], pl, sizeof(Player));
    if (ns) std::memcpy(sim.doors[i].data(), doors, sizeof(DoorState) * ns);
    sim.active_doors[i].assign(act, act + nact);
}
