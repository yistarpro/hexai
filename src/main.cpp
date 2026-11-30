#include <iostream>
#include <array>
#include <fstream>
#include <functional>
#include <map>
#include <sys/stat.h>
#include <sys/resource.h>

#include "FHEController.h"

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#define GREEN_TEXT "\033[1;32m"
#define RED_TEXT "\033[1;31m"
#define RESET_COLOR "\033[0m"


void check_arguments(int argc, char *argv[]);
vector<double> read_image(const char *filename);

void executeResNet20();

Ctxt initial_layer(const Ctxt& in);
Ctxt layer1(const Ctxt& in);
Ctxt layer2(const Ctxt& in);
Ctxt layer3(const Ctxt& in);
Ctxt final_layer(const Ctxt& in);

FHEController controller;
extern int g_er20_boots;   // total bootstraps that actually fired

int generate_context;
string input_filename;
int s128_relu_degree = 119;               // "relu N": s128 ReLU degree (119 default; 59 = ablation)
string s128_weights;                      // "weights DIR": s128 weight folder, relative to the repo root
bool run_gradcam = false;                 // "gradcam" mode: load checkpoints/layer3.bin -> CAM heatmaps
bool run_s128 = false;                    // "s128" mode: 128x128 CXR-14 network
void executeResNet20_s128();
void xai_round2_s128(int n, int depth, int cls);
vector<double> read_image_polyphase(const char* filename);
int verbose = 2;
bool test;
bool plain;


int main(int argc, char *argv[]) {

    check_arguments(argc, argv);

    if (test) {
        controller.test_context();
        exit(0);
    }

    if (generate_context == -1) {
        cerr << "You either have to use the argument \"generate_keys\" or \"load_keys\"!\nIf it is your first time, you could try "
                "with \"./LowMemoryFHEResNet20 generate_keys 1\"\nCheck the README.md.\nAborting. :-(" << endl;
        exit(1);
    }

    if (generate_context > 0) {
        switch (generate_context) {
            case 1:
                controller.generate_context(16, 52, 48, 2, 3, 3, 59, true);
                break;
            case 2:
                controller.generate_context(16, 50, 46, 3, 4, 4, 200, true);
                break;
            case 3:
                controller.generate_context(16, 50, 46, 3, 5, 4, 119, true);
                break;
            case 4:
                controller.generate_context(16, 48, 44, 2, 4, 4, 59, true);
                break;
            case 5:
                // Deep budget: logN17, scale 47, firstMod 48, {4,4}, multDepth=2500/47=53, deg-59
                controller.generate_context(17, 48, 47, 3, 4, 4, 59, true, true);
                break;
            case 6:
                // s128 (128x128 CXR-14): same configuration, but the key sets below are the
                // s128 ones (65536/32768/16384 slots).
                controller.generate_context(17, 48, 47, 3, 4, 4, 59, true, true);
                break;
            default:
                controller.generate_context(true);
                break;
        }

        if (verbose > 1) cout << "Basic context built. Now generating bootstrapping and rotations keys..." << endl;

        if (verbose > 1) cout << "(It may take a while, depending on the machine)" << endl;


        if (generate_context == 6) {
            // ---------------- s128 key sets ----------------
            // stem + layer1: img_width 64, block 4096, 65536 slots
            vector<int> k1 = {1, -1, 64, -64, 63, -63, 65, -65};
            for (int k = 1; k <= 15; k++) k1.push_back(-4096 * k);
            controller.generate_bootstrapping_and_rotation_keys(k1, 65536, true, "rotations-s128-layer1.bin");
            cout << "1/6 done." << endl;

            controller.clear_context(65536);
            controller.load_context(false);
            controller.generate_rotation_keys(FHEController::compact_rotations(16, 64, 64), true,
                                              "rotations-s128-layer2-downsample.bin");
            cout << "2/6 done." << endl;

            controller.clear_context(0);
            controller.load_context(false);
            vector<int> k2 = {1, -1, 32, -32, 31, -31, 33, -33};
            for (int k = 1; k <= 31; k++) k2.push_back(-1024 * k);
            controller.generate_bootstrapping_and_rotation_keys(k2, 32768, true, "rotations-s128-layer2.bin");
            cout << "3/6 done." << endl;

            controller.clear_context(32768);
            controller.load_context(false);
            controller.generate_rotation_keys(FHEController::compact_rotations(32, 32, 32), true,
                                              "rotations-s128-layer3-downsample.bin");
            cout << "4/6 done." << endl;

            controller.clear_context(0);
            controller.load_context(false);
            vector<int> k3 = {1, -1, 16, -16, 15, -15, 17, -17};
            for (int k = 1; k <= 63; k++) k3.push_back(-256 * k);
            controller.generate_bootstrapping_and_rotation_keys(k3, 16384, true, "rotations-s128-layer3.bin");
            cout << "5/6 done." << endl;

            controller.clear_context(16384);
            controller.load_context(false);
            vector<int> kf;
            for (int p = 1; p <= 8192; p <<= 1) { kf.push_back(p); kf.push_back(-p); }
            kf.push_back(-13);                                  // repeat() for 14 classes
            controller.generate_rotation_keys(kf, true, "rotations-s128-finallayer.bin");
            cout << "6/6 done!" << endl;

            controller.clear_context(0);
            controller.load_context(false);
            cout << "s128 context created correctly." << endl;
            return 0;
        }

        // LowMem serial keys + ER20 keys (8-rot kernel {+-31,+-33} and parallel channel {-1024*k})
        vector<int> l1keys = {1, -1, 32, -32, -1024, 31, -31, 33, -33};
        for (int k = 2; k <= 15; k++) l1keys.push_back(-1024 * k);
        controller.generate_bootstrapping_and_rotation_keys(l1keys,
                                                            16384,
                                                            true,
                                                            "rotations-layer1.bin");
        // Release and reload the context after each serialization; otherwise OpenFHE reports a
        // deserialization error.
        if (verbose > 1) cout << "1/6 done." << endl;
        controller.clear_context(16384);
        controller.load_context(false);
        controller.generate_rotation_keys({1, 2, 4, 8, 64-16, -(1024 - 256), (1024 - 256) * 32, -8192},
                                          true,
                                          "rotations-layer2-downsample.bin");
        if (verbose > 1) cout << "2/6 done." << endl;
        controller.clear_context(0);
        controller.load_context(false);
        vector<int> l2keys = {1, -1, 16, -16, -256, 15, -15, 17, -17};
        for (int k = 2; k <= 31; k++) l2keys.push_back(-256 * k);
        controller.generate_bootstrapping_and_rotation_keys(l2keys,
                                          8192,
                                          true,
                                          "rotations-layer2.bin");
        if (verbose > 1) cout << "3/6 done." << endl;
        controller.clear_context(8192);
        controller.load_context(false);
        controller.generate_rotation_keys({1, 2, 4, 32 - 8, -(256 - 64), (256 - 64) * 64, -4096},
                                          true,
                                          "rotations-layer3-downsample.bin");
        if (verbose > 1) cout << "4/6 done." << endl;
        controller.clear_context(0);
        controller.load_context(false);
        vector<int> l3keys = {1, -1, 8, -8, -64, 7, -7, 9, -9};
        for (int k = 2; k <= 63; k++) l3keys.push_back(-64 * k);
        controller.generate_bootstrapping_and_rotation_keys(l3keys,
                                          4096,
                                          true,
                                          "rotations-layer3.bin");
        if (verbose > 1)cout << "5/6 done." << endl;
        controller.clear_context(4096);
        controller.load_context(false);
        controller.generate_rotation_keys({1, 2, 4, 8, 16, 32, -15, 64, 128, 256, 512, 1024, 2048}, true, "rotations-finallayer.bin");
        if (verbose > 1) cout << "6/6 done!" << endl;

        controller.clear_context(0);
        controller.load_context(false);

        cout << "Context created correctly." << endl;
        exit(0);

    } else {
        controller.load_context(verbose > 1);
    }

    if (const char* w = getenv("ER20_WIDTH")) {
        controller.er20_width = atoi(w);
        cout << "ER20 parallel conv ENABLED, width=" << controller.er20_width << endl;
    }
    if (getenv("ER20_SINGLE_BTS")) {
        extern bool g_er20_single; g_er20_single = true;
        cout << "Ablation: single-iteration bootstrapping (default is Meta-BTS)" << endl;
    }
    executeResNet20();
}

// UNIFIED-SLOT BOOTSTRAP (CIFAR): one key set at 16384 serves every stage. A ciphertext using fewer
// slots is viewed at 16384 (CKKS sparse packing replicates it), refreshed, then viewed back. This
// removes the 8192/4096 bootstrap key sets entirely -- 1 set instead of 3, and no key swapping.
static const uint32_t CIFAR_SLOTS = 16384;
static const int D_RELU        = 6;             // deg-59 ReLU depth (measured)
// Reserve must satisfy R >= F + 1, where F is the depth traversed before the NEXT gate: the +1 keeps
// the ciphertext bootstrappable (EvalBootstrap fails at level 52 of 53, i.e. one modulus left).
static const int RES_FORK      = 2 + D_RELU + 1;    // regular fork (conv+ReLU+conv) + 1
static const int RES_JOIN      = D_RELU + 1;    // post-join: ReLU (d) + 1 so the result
                                               // stays bootstrappable (level 52 of 53 fails)
static const int RES_DOWN_CIF  = 3 + 6 + D_RELU + 1;   // CIFAR downsample fork (compaction 6) + 1

static Ctxt boot16k(const Ctxt& c, int reserve = RES_FORK) {
    controller.boot_reserve = reserve;
    uint32_t s = c->GetSlots();
    if (s == CIFAR_SLOTS) return controller.bootstrap(c, verbose > 1);
    Ctxt t = c->Clone();
    t->SetSlots(CIFAR_SLOTS);
    Ctxt r = controller.bootstrap(t, verbose > 1);
    r->SetSlots(s);
    return r;
}

void executeResNet20() {
    if (verbose >= 0) cout << "Encrypted ResNet20 classification started." << endl;

    if (getenv("KEYTEST")) {
        // Does a rotation key generated at N slots work on a ciphertext with FEWER slots?
        vector<int> rk = {1, 2, 4, 256, 1024, -256, -1024};
        cout << "generating rotation keys @16384..." << endl;
        controller.generate_bootstrapping_and_rotation_keys(rk, 16384, false, "");
        for (int slots : {16384, 8192, 4096}) {
            vector<double> v(slots, 0.0);
            for (int i = 0; i < slots; i++) v[i] = i % 97;
            for (int stride : {1, 256, 1024}) {
                Ctxt c = controller.encrypt(v, 5, slots);
                try {
                    Ctxt r = controller.rotsum_blocks(c, stride, 2);
                    vector<double> out = controller.decrypt_tovector(r, 4);
                    printf("  slots=%5d  rot=%5d  OK    (first slot %.1f)\n", slots, stride, out[0]);
                } catch (const std::exception& e) {
                    string w = e.what();
                    printf("  slots=%5d  rot=%5d  FAIL  (%s)\n", slots, stride,
                           w.substr(0, 60).c_str());
                }
                fflush(stdout);
            }
        }
        return;
    }

    if (getenv("BOOTTEST")) {
        // Which message magnitudes survive the s128 bootstrap (Meta-BTS, 65536 slots)? The backward pass
        // bootstraps gradients in true units, up to |g| ~ 400 on test images. A fixed pattern of max
        // exactly M is encrypted at a high level, bootstrapped, decrypted and compared.
        const int slots = 65536;
        controller.generate_bootstrapping_and_rotation_keys({1}, slots, false, "");
        printf("  ReLU degree %d: p(0) = %.6e\n", controller.relu_degree, controller.relu_at_zero());
        vector<double> base(slots);
        for (int i = 0; i < slots; i++) base[i] = sin(0.37 * i) * cos(0.011 * i);
        double bmax = 0.0;
        for (double b : base) bmax = max(bmax, fabs(b));
        for (double M : {0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0}) {
            vector<double> v(slots);
            for (int i = 0; i < slots; i++) v[i] = M * base[i] / bmax;
            Ctxt c = controller.encrypt(v, controller.circuit_depth - 4, slots);
            controller.boot_reserve = controller.circuit_depth;          // force the bootstrap
            try {
                Ctxt r = controller.bootstrap(c, false);
                vector<double> out = controller.decrypt_tovector(r, slots);
                double err = 0.0;
                for (int i = 0; i < slots; i++) err = max(err, fabs(out[i] - v[i]));
                printf("  M=%6.1f  level %d->%d  max|err| %.3e  rel %.3e\n", M, (int)c->GetLevel(),
                       (int)r->GetLevel(), err, err / M);
            } catch (const std::exception& e) {
                printf("  M=%6.1f  FAIL (%s)\n", M, string(e.what()).substr(0, 80).c_str());
            }
            fflush(stdout);
        }
        return;
    }

    if (run_s128) {
        executeResNet20_s128();
        return;
    }

    if (run_gradcam) {
        // Encrypted CAM (last-layer Grad-CAM) from the saved last-conv activation, without a forward pass.
        // heatmap_c = Σ_k w^c_k · A^k (FC weights); ReLU/normalize/upsample done client-side after.
        Ctxt resLayer3;
        Serial::DeserializeFromFile("../checkpoints/layer3.bin", resLayer3, SerType::BINARY);
        auto maps = controller.gradcam(resLayer3, 10, 64, 64);              // 10 classes, 64 ch, 8x8 spatial
        ofstream f("../gradcam_heatmaps.txt");
        for (auto& hm : maps) {
            for (size_t i = 0; i < hm.size(); i++) f << hm[i] << (i + 1 < hm.size() ? " " : "");
            f << "\n";
        }
        f.close();
        cout << "Grad-CAM/CAM: 10 class heatmaps (8x8) written to gradcam_heatmaps.txt" << endl;
        return;
    }

    Ctxt firstLayer, resLayer1, resLayer2, resLayer3, finalRes;

    bool print_intermediate_values = false;
    bool print_bootstrap_precision = false;

    if (verbose > 1) {
        print_intermediate_values = true;
        print_bootstrap_precision = true;
    }

    if (input_filename.empty()) {
        input_filename = "../inputs/luis.png";
        if (verbose >= 0) cout << "You did not set any input, I use " << GREEN_TEXT << "../inputs/luis.png" << RESET_COLOR << "." << endl;
    } else {
        if (verbose >= 0) cout << "I am going to encrypt and classify " << GREEN_TEXT<< input_filename << RESET_COLOR << "." << endl;
    }

    vector<double> input_image = read_image(input_filename.c_str());

    Ctxt in = controller.encrypt(input_image, controller.circuit_depth - 4 - get_relu_depth(controller.relu_degree));

    // UNIFIED, ON-THE-FLY KEYGEN (mirrors the s128 path): one bootstrap key set at 16384 plus every
    // rotation index the whole network needs, generated in-process. Nothing is loaded or swapped, so
    // no later deserialization can replace the automorphism key map.
    {
        vector<int> rk;
        for (int w : {32, 16, 8}) { rk.push_back(1); rk.push_back(-1);
            rk.push_back(w); rk.push_back(-w); rk.push_back(w-1); rk.push_back(-(w-1));
            rk.push_back(w+1); rk.push_back(-(w+1)); }
        for (int k = 1; k <= 15; k++) rk.push_back(-1024 * k);      // layer1 channel reduction
        for (int k = 1; k <= 31; k++) rk.push_back(-256 * k);       // layer2
        for (int k = 1; k <= 63; k++) rk.push_back(-64 * k);        // layer3
        for (int r : FHEController::compact_rotations(16, 32, 32)) rk.push_back(r);   // l2 compact
        for (int r : FHEController::compact_rotations(32, 16, 16)) rk.push_back(r);   // l3 compact
        for (int r : {1,2,4,8,16,32,-15,64,128,256,512,1024,2048})         rk.push_back(r);  // head
        for (int p = 1; p <= 16384; p <<= 1) { rk.push_back(p); rk.push_back(-p); }
        // union with the per-stage key lists of the baseline, so no constant is missed
        for (int r : {64-16, -(1024-256), (1024-256)*32, -8192,
                      32-8,  -(256-64),   (256-64)*64,   -4096,
                      -1024, -256, -64, -15, 24576, 12288, 6144, -768, -192})
            rk.push_back(r);
        sort(rk.begin(), rk.end()); rk.erase(unique(rk.begin(), rk.end()), rk.end());
        rk.erase(remove(rk.begin(), rk.end(), 0), rk.end());
        cout << "generating " << rk.size() << " rotation keys + bootstrap keys @16384 slots..." << endl;
        auto kt = start_time();
        controller.generate_bootstrapping_and_rotation_keys(rk, 16384, false, "");
        print_duration(kt, "keygen (on the fly, unified 16384)");
    }

    if (print_bootstrap_precision){
        controller.bootstrap_precision(controller.encrypt(input_image, controller.circuit_depth - 2));
    }

    auto start = start_time();

    firstLayer = initial_layer(in);
    if (print_intermediate_values) controller.print(firstLayer, 16384, "Initial layer: ");

    /*
     * Layer 1: 16 channels of 32x32
     */
    auto startLayer = start_time();
    resLayer1 = layer1(firstLayer);
    Serial::SerializeToFile("../checkpoints/layer1.bin", resLayer1, SerType::BINARY);
    if (print_intermediate_values) controller.print(resLayer1, 16384, "Layer 1: ");
    if (verbose > 0) print_duration(startLayer, "Layer 1 took:");

    /*
     * Layer 2: 32 channels of 16x16
     */
    startLayer = start_time();
    Serial::DeserializeFromFile("../checkpoints/layer1.bin", resLayer1, SerType::BINARY);
    resLayer2 = layer2(resLayer1);
    Serial::SerializeToFile("../checkpoints/layer2.bin", resLayer2, SerType::BINARY);
    if (print_intermediate_values) controller.print(resLayer2, 8192, "Layer 2: ");
    if (verbose > 0) print_duration(startLayer, "Layer 2 took:");

    /*
     * Layer 2: 64 channels of 8x8
     */
    startLayer = start_time();
    Serial::DeserializeFromFile("../checkpoints/layer2.bin", resLayer2, SerType::BINARY);
    resLayer3 = layer3(resLayer2);
    Serial::SerializeToFile("../checkpoints/layer3.bin", resLayer3, SerType::BINARY);
    if (print_intermediate_values) controller.print(resLayer3, 4096, "Layer 3: ");
    if (verbose > 0) print_duration(startLayer, "Layer 3 took:");


    Serial::DeserializeFromFile("../checkpoints/layer3.bin", resLayer3, SerType::BINARY);
    finalRes = final_layer(resLayer3);
    Serial::SerializeToFile("../checkpoints/finalres.bin", finalRes, SerType::BINARY);

    if (verbose > 0) print_duration_yellow(start, "The evaluation of the whole circuit took: ");
    cout << "TOTAL BOOTSTRAPS (actual, gated): " << g_er20_boots << endl;
}

// ============================ s128 network (128x128 CXR-14) ============================
// Weights: ../weights_s128 (validated against PyTorch by the exporter).
// Slot map: stem/layer1 img_width 64, block 4096, 65536 slots (16 ch)
//           layer2      img_width 32, block 1024, 32768 slots (32 ch)
//           layer3      img_width 16, block  256, 16384 slots (64 ch)

static const int S128_W = 16;                          // ER20 parallel width for the s128 net
static const uint32_t S128_SLOTS = 65536;              // full packing; one bootstrap key set serves all stages

// One network description for the whole 6n+2 family (ResNet-20/32/44/56). The three stages have the
// same geometry at every depth; only the number of blocks per stage n changes. Stages 2 and 3 open
// with a downsampling block; blocks are numbered globally 1..3n, as the exporter names them.
struct S128Stage { int img_width, C, block, nslots; };
static const S128Stage S128_STAGES[3] = {
    {64, 16, 4096, 65536},                                     // stage 1: 16 ch @ 64x64
    {32, 32, 1024, 32768},                                     // stage 2: 32 ch @ 32x32
    {16, 64,  256, 16384},                                     // stage 3: 64 ch @ 16x16
};

// Written by tools/export_s128_weights.py next to the weights (<weights>/net.txt): "blocks n".
// The ReLU scales (per channel, mapping each ReLU input into [-1,1] for the ReLU interpolant) are folded
// into the weight files, since relu(s*z) = s*relu(z) for s > 0. The circuit therefore evaluates every
// convolution and ReLU at unit scale; the only per-channel factor left at run time is the identity
// shortcut's layer{i}-shortcut.bin = s_join / s_in, one plaintext multiply as the scalar was before.
static int read_s128_blocks(const string& dir) {
    ifstream f(dir + "net.txt");
    string key;
    int n = 0;
    if (!(f >> key >> n) || key != "blocks" || n <= 0) {
        cerr << "missing or malformed " << dir << "net.txt (written by tools/export_s128_weights.py)" << endl;
        exit(1);
    }
    return n;
}

static const char* CXR14[14] = {"Atelectasis","Cardiomegaly","Effusion","Infiltration","Mass","Nodule",
                                "Pneumonia","Pneumothorax","Consolidation","Edema","Emphysema",
                                "Fibrosis","Pleural_Thickening","Hernia"};

// Client-side POLYPHASE input packing (plaintext, free): block b = 4*ci + (2p+q) holds
// P[p][q][ci][i,j] = in[ci, 2i+p, 2j+q] as a 64x64 map. This is what makes the stride-2 stem
// an ordinary convbn_par call.
vector<double> read_image_polyphase(const char* filename) {
    int width = 128, height = 128, channels = 3;
    unsigned char* data = stbi_load(filename, &width, &height, &channels, 3);
    if (!data) {
        cerr << "Could not load the image in " << filename << endl;
        return vector<double>();
    }
    const int Ho = 64, blk = Ho * Ho;
    vector<double> v((size_t)16 * blk, 0.0);
    for (int ci = 0; ci < 3; ci++)
        for (int p = 0; p < 2; p++)
            for (int q = 0; q < 2; q++) {
                int b = 4 * ci + 2 * p + q;
                for (int i = 0; i < Ho; i++)
                    for (int j = 0; j < Ho; j++) {
                        int r = 2 * i + p, c = 2 * j + q;
                        v[(size_t)b * blk + i * Ho + j] =
                            static_cast<double>(data[3 * (r * 128 + c) + ci]) / 255.0;
                    }
            }
    stbi_image_free(data);
    return v;
}

static Ctxt boot_full(const Ctxt& c, int reserve);

// Bootstrap reserves of the s128 network. A gate boots when level >= circuit_depth - reserve, and the
// reserve must cover the depth F traversed before the next gate plus one (bootstrapping fails at level
// 52 of 53). Each depends on the ReLU depth D, set from the ReLU degree in executeResNet20_s128:
//   fork: conv + ReLU + conv (+1)     join: ReLU (+1)
//   down: conv + repack 7 + ReLU (+1) pre-ReLU: ReLU + conv (+1)
static int S128_RES_FORK, S128_RES_JOIN, S128_RES_DOWN, S128_RES_PRE_RELU;
static void set_s128_reserves(int D) {
    S128_RES_FORK = 2 + D + 1;
    S128_RES_JOIN = D + 1;
    S128_RES_DOWN = 3 + 7 + D + 1;
    S128_RES_PRE_RELU = D + 2;
}

// SANITY-CHECK INSTRUMENTATION (env DBG_S128=1): decrypt after every conv and every ReLU.
// Expected invariant: after a conv, max|slot| ~= scale*true_max ~= 0.83 (by construction of the
// scales); after a ReLU, max|slot| ~= the true activation max for that layer (plaintext reference
// from the exporter). A divergence localises the faulty layer.
static bool DBG_S128 = getenv("DBG_S128") != nullptr;
static void dbg128(const string& tag, const Ctxt& c) {
    if (!DBG_S128) return;
    try {
        vector<double> v = controller.decrypt_tovector(c, (int)c->GetSlots());
        double m = 0.0;
        for (double z : v) m = max(m, fabs(z));
        printf("      [dbg %-20s] max|slot|=%9.4f  lvl=%2d  slots=%u\n",
               tag.c_str(), m, (int)c->GetLevel(), (unsigned)c->GetSlots());
    } catch (const exception& e) {
        printf("      [dbg %-20s] DECODE FAIL  lvl=%2d\n", tag.c_str(), (int)c->GetLevel());
    }
    fflush(stdout);
}

// Forward-pass values the encrypted explanation reuses (round 2), recorded when "xai" is requested for
// every block the backward pass will cross (stages after `stop`): the block input after its entry
// check (the Layer-CAM activation at that point, at a low level) and the inputs of its two ReLUs (z1:
// after conv1 or the repack, z2: after the join), all in their scaled form; plus the network output
// A3 for CAM. `stop` comes from <weights>/xai.txt (2: maps down to the stage-2 output; 1: down to the
// stage-1 output) and can be raised with "xaistop 2".
struct XaiBlock {
    int j, s;                             // 1-based global block index, 0-based stage
    bool down;
    Ctxt ain, z1, z2;
};
struct XaiTrace {
    bool on = false;
    int stop = 2;
    Ctxt A3;
    vector<XaiBlock> blocks;
};
static XaiTrace xai;
int s128_xai_class = -2;                  // "xai C": explain finding C (-1 = the top finding); -2 = off
int s128_xai_stop = 0;                    // "xaistop N": override <weights>/xai.txt
static int s128_top = -1;

static XaiBlock* xai_block(int j, int s, bool down, const Ctxt& ain) {
    if (!xai.on || s < xai.stop) return nullptr;
    xai.blocks.push_back({j, s, down, ain, nullptr, nullptr});
    return &xai.blocks.back();
}

static Ctxt residual_block_s128(const Ctxt& in, const string& name, int j, int stage,
                                int img_width, int C, int block, int nslots) {
    Ctxt x = boot_full(in, S128_RES_FORK);
    XaiBlock* rec = xai_block(j, stage, false, x);
    Ctxt res = controller.convbn_par_named(x, name + "-conv1bn1", img_width, C, block, nslots, 1.0, S128_W);
    dbg128(name + "-conv1bn1", res);
    if (rec) rec->z1 = res;
    res = controller.relu(res, 1.0, verbose > 1);
    dbg128(name + "-conv1bn1:relu", res);
    res = controller.convbn_par_named(res, name + "-conv2bn2", img_width, C, block, nslots, 1.0, S128_W);
    dbg128(name + "-conv2bn2", res);
    // identity, brought from the block input's channel scales to the join's
    Ptxt sc = controller.encode(read_values_from_file(controller.weights_dir + name + "-shortcut.bin"),
                                x->GetLevel(), nslots);
    res = controller.add(res, controller.mult(x, sc));
    res = boot_full(res, S128_RES_JOIN);   // post-join
    if (rec) rec->z2 = res;
    res = controller.relu(res, 1.0, verbose > 1);
    dbg128(name + "-conv2bn2:relu(+res)", res);
    return res;
}

// Downsample block: conv at full input res (weights carry the stride-2 mask) -> compact and merge the
// two halves (down_repack picks the order from the slot occupancy).
// FULL-SLOT BOOTSTRAP POLICY: one bootstrap key set at the full 65536 slots serves every stage, so no
// per-slot-size bootstrap keys are generated or swapped. A ciphertext using fewer slots is viewed at
// full packing (CKKS sparse packing replicates it), refreshed, then viewed back at its own slot count.
static Ctxt boot_full(const Ctxt& c, int reserve) {
    controller.boot_reserve = reserve;
    uint32_t s = c->GetSlots();
    if (s == S128_SLOTS) return controller.bootstrap(c, verbose > 1);
    Ctxt t = c->Clone();
    t->SetSlots(S128_SLOTS);
    Ctxt r = controller.bootstrap(t, verbose > 1);
    r->SetSlots(s);
    return r;
}

static Ctxt downsample_block_s128(const Ctxt& in, const string& name, int j, int stage, int img_width,
                                  int Cin, int block, int nslots) {
    const string sx = name + "-conv1bn1", dx = name + "dx-conv1bn1", conv2 = name + "-conv2bn2";
    const double sSx = 1.0, sDx = 1.0, s2 = 1.0;               // scales are folded into the weights
    Ctxt x = boot_full(in, S128_RES_DOWN);
    XaiBlock* rec = xai_block(j, stage, true, x);
    vector<Ctxt> rsx = controller.convbn_par_down(x, sx, img_width, Cin, block, nslots, sSx, S128_W);
    vector<Ctxt> rdx = controller.convbn_par_down(x, dx, img_width, Cin, block, nslots, sDx, S128_W, true);

    const int half = Cin * (block / 4);                        // slots per compacted half
    Ctxt fullSx = controller.down_repack(rsx[0], rsx[1], Cin, img_width, img_width, S128_SLOTS);
    Ctxt fullDx = controller.down_repack(rdx[0], rdx[1], Cin, img_width, img_width, S128_SLOTS);

    dbg128(sx + ":merged", fullSx);
    dbg128(dx + ":merged", fullDx);
    fullSx = boot_full(fullSx, S128_RES_PRE_RELU);             // repack costs 7 levels -> refresh here
    if (rec) rec->z1 = fullSx;
    fullSx = controller.relu(fullSx, sSx, verbose > 1);
    dbg128(sx + ":relu", fullSx);
    fullSx = controller.convbn_par_named(fullSx, conv2, img_width / 2, 2 * Cin, block / 4, 2 * half, s2, S128_W);
    dbg128(conv2, fullSx);
    Ctxt res = controller.add(fullSx, fullDx);
    res = boot_full(res, S128_RES_JOIN);   // post-join
    if (rec) rec->z2 = res;
    res = controller.relu(res, s2, verbose > 1);
    dbg128(conv2 + ":relu(+res)", res);
    return res;
}

Ctxt final_layer_s128(const Ctxt& in) {
    controller.num_slots = 16384;                              // 64 ch x 16x16
    const int spatial = 256, C = 64, NC = 14;

    Ctxt res = controller.rotsum(in, spatial);                 // per-channel spatial sum
    res = controller.mult(res, controller.mask_mod(spatial, res->GetLevel(), 1.0 / spatial));
    dbg128("avgpool", res);                                    // channel means now at stride `spatial`

    // Replicate each mean across 16 consecutive slots (>= NC), as CIFAR's repeat(.,16) does.
    res = controller.repeat(res, 16);

    // FC weights must be laid out at the SAME stride as the means. CIFAR gets away with blocks of 64
    // only because there spatial == 64; here spatial == 256, so the stride is 256, not 64.
    vector<double> raw = read_values_from_file(controller.weights_dir + "fc.bin");   // raw[c*NC + j]
    vector<double> w((size_t)controller.num_slots, 0.0);
    for (int c = 0; c < C; c++)
        for (int j = 0; j < NC; j++)
            w[(size_t)c * spatial + j] = raw[(size_t)c * NC + j];
    Ptxt weight = controller.encode(w, res->GetLevel(), controller.num_slots);
    res = controller.mult(res, weight);

    // Sum the C channel blocks (spaced `spatial` apart) into slots 0..NC-1.
    res = controller.rotsum_blocks(res, spatial, C);

    vector<double> logits = controller.decrypt_tovector(res, NC);
    vector<double> bias = read_values_from_file(controller.weights_dir + "fc-bias.bin");
    cout << "logits: ";
    for (int j = 0; j < NC; j++) { logits[j] += bias[j]; printf("%.6f ", logits[j]); }
    cout << endl;
    int top = distance(logits.begin(), max_element(logits.begin(), logits.end()));
    cout << "Top pathology: " << YELLOW_TEXT << CXR14[top] << RESET_COLOR << " (index " << top << ")" << endl;
    s128_top = top;
    return res;
}

// ============================ encrypted explanation (round 2) ============================
// The client returns a selection mask for finding c: a fresh encryption with a 1 at slot 256k + c of
// every channel block k (stage-3 layout: 64 blocks of 16x16). The server never sees c.
//   head_weights(mask, W): v[k][p] = W[c][k] spread over block k (one plaintext product, a sum of 16
//                          neighbouring slots, a mask keeping slot 256k, and a doubling replication).
//   CAM (= Grad-CAM at the last layer):  sum_k v_k A3_k with v from fc.bin (head weights / last scale)
//   Layer-CAM at the last layer:         same with ReLU(head weights)
//   Layer-CAM at every block input the   backward pass from the head through every block of the
//   backward pass crosses:               stages after `stop` (transposed convs, ReLU-derivative
//                                        masks), then sum_k ReLU(g_k) A_k at each block input; the
//                                        deepest is the output of stage `stop`. Fusion is client-side.
// The maps are returned before the final ReLU, normalization and upsampling (client-side).
static const int S3_W = 16, S3_C = 64, S3_BLOCK = 256, S3_SLOTS = 16384;

static Ctxt head_weights(const Ctxt& mask, const string& file) {
    const int NC = 14;
    vector<double> raw = read_values_from_file(controller.weights_dir + file);   // raw[k*NC + j]
    vector<double> w(S3_SLOTS, 0.0), keep(S3_SLOTS, 0.0);
    for (int k = 0; k < S3_C; k++) {
        for (int j = 0; j < NC; j++) w[S3_BLOCK * k + j] = raw[k * NC + j];
        keep[S3_BLOCK * k] = 1.0;
    }
    Ctxt x = controller.mult(mask, controller.encode(w, mask->GetLevel(), S3_SLOTS));
    x = controller.rotsum(x, 16);                               // slot 256k collects W[c][k]
    x = controller.mult(x, controller.encode(keep, x->GetLevel(), S3_SLOTS));
    for (int t = 1; t < S3_BLOCK; t <<= 1) x = controller.add(x, controller.rotate(x, -t));
    return x;
}

static vector<double> channel_map(const Ctxt& weights_or_grad, const Ctxt& act, int block, int C) {
    Ctxt m = controller.rotsum_blocks(controller.mult(weights_or_grad, act), block, C);
    return controller.decrypt_tovector(m, block);              // client: decrypt the map
}

// Evaluate f on several ciphertexts of the same slot count at once. Item i, multiplied by the plaintext
// pre[i] (its own slot count), goes into its share of a full-slot ciphertext; the shared ciphertext is
// refreshed and f is evaluated once; each share is then masked, moved back, and replicated so that it
// is periodic in its own slot count again. One bootstrap and one evaluation serve full/nslots items.
static vector<Ctxt> packed_eval(const vector<Ctxt>& xs, const vector<vector<double>>& pre, int nslots,
                                const function<Ctxt(const Ctxt&)>& f) {
    const int full = (int)S128_SLOTS;
    const int Q = full / nslots;
    vector<Ctxt> out(xs.size());
    for (size_t g0 = 0; g0 < xs.size(); g0 += Q) {
        const size_t cnt = min((size_t)Q, xs.size() - g0);
        Ctxt packed;
        for (size_t q = 0; q < cnt; q++) {
            Ctxt t = boot_full(xs[g0 + q], 3)->Clone();           // input must stay bootstrappable
            t->SetSlots(full);
            vector<double> pq(full, 0.0);
            for (int i = 0; i < nslots; i++) pq[q * nslots + i] = pre[g0 + q][i];
            t = controller.mult(t, controller.encode(pq, t->GetLevel(), full));
            packed = (q == 0) ? t : controller.add(packed, t);
        }
        packed = boot_full(packed, controller.circuit_depth);   // always refresh
        Ctxt r = f(packed);
        for (size_t q = 0; q < cnt; q++) {
            Ctxt t = r;
            if (Q > 1) {
                vector<double> mq(full, 0.0);
                for (int i = 0; i < nslots; i++) mq[q * nslots + i] = 1.0;
                t = controller.mult(r, controller.encode(mq, r->GetLevel(), full));
                int amt = (int)q * nslots;
                if (amt > full / 2) amt -= full;
                if (amt != 0) t = controller.rotate(t, amt);
                for (int k = nslots; k < full; k <<= 1) t = controller.add(t, controller.rotate(t, -k));
            }
            t->SetSlots(nslots);
            out[g0 + q] = t;
        }
    }
    return out;
}

// Group ciphertexts by slot count and run packed_eval on each group.
static void packed_eval_all(vector<Ctxt>& xs, const vector<vector<double>>& pre,
                            const function<Ctxt(const Ctxt&)>& f) {
    map<int, vector<size_t>> groups;
    for (size_t i = 0; i < xs.size(); i++) groups[(int)xs[i]->GetSlots()].push_back(i);
    for (auto& [nslots, idx] : groups) {
        vector<Ctxt> in;
        vector<vector<double>> p;
        for (size_t i : idx) { in.push_back(xs[i]); p.push_back(pre[i]); }
        vector<Ctxt> r = packed_eval(in, p, nslots, f);
        for (size_t k = 0; k < idx.size(); k++) xs[idx[k]] = r[k];
    }
}

static void write_map(const string& path, const vector<double>& m) {
    ofstream f(path);
    for (size_t i = 0; i < m.size(); i++) f << m[i] << (i + 1 < m.size() ? " " : "\n");
}

static Ctxt tconv(const Ctxt& x, const string& stem, const S128Stage& g) {
    return controller.convbn_par_named(x, stem, g.img_width, g.C, g.block, g.nslots, 1.0, S128_W);
}

void xai_round2_s128(int n, int depth, int cls) {
    cout << "XAI round 2: explaining finding " << cls << " (" << CXR14[cls] << "), backward to the output of stage "
         << xai.stop << endl;
    string stem = input_filename.substr(input_filename.find_last_of('/') + 1);
    stem = stem.substr(0, stem.find_last_of('.'));
    const string tag = "../xai_out/r" + to_string(depth) + "_d" + to_string(controller.relu_degree)
                       + "_c" + to_string(cls) + "_" + stem;
    mkdir("../xai_out", 0777);

    // ---- client: selection mask
    vector<double> sel(S3_SLOTS, 0.0);
    for (int k = 0; k < S3_C; k++) sel[S3_BLOCK * k + cls] = 1.0;
    Ctxt mask = controller.encrypt(sel, 18, S3_SLOTS);

    // ---- last layer: CAM (= Grad-CAM) and Layer-CAM, 16x16
    write_map(tag + "_cam.txt", channel_map(head_weights(mask, "fc.bin"), xai.A3, S3_BLOCK, S3_C));
    write_map(tag + "_lcam3.txt", channel_map(head_weights(mask, "fc-relu.bin"), xai.A3, S3_BLOCK, S3_C));
    cout << "  CAM and last-layer Layer-CAM done" << endl;

    // ---- ReLU-derivative masks of every ReLU input the backward pass crosses (exact derivative of the
    //      polynomial the forward evaluated), packed by slot count
    vector<Ctxt> zs;
    for (auto& b : xai.blocks) { zs.push_back(b.z1); zs.push_back(b.z2); }
    vector<vector<double>> ones;
    for (auto& z : zs) ones.push_back(vector<double>(z->GetSlots(), 1.0));
    packed_eval_all(zs, ones, [](const Ctxt& c) { return controller.relu_derivative(c, verbose > 1); });

    // ---- backward pass (true units), last block to first; the gradient at each block input is kept
    Ctxt g = head_weights(mask, "fc-true.bin");                 // gradient of HW * logit_c at A3
    vector<Ctxt> grads(xai.blocks.size());
    for (int i = (int)xai.blocks.size() - 1; i >= 0; i--) {
        const XaiBlock& b = xai.blocks[i];
        const Ctxt& d1 = zs[2 * i];
        const Ctxt& d2 = zs[2 * i + 1];
        const S128Stage& cur = S128_STAGES[b.s];
        const string name = "layer" + to_string(b.j);
        if (!b.down) {
            g = boot_full(g, 6);                                // mult, conv, mult, conv; output <= 50
            Ctxt gz2 = controller.mult(g, d2);
            Ctxt gz1 = controller.mult(tconv(gz2, name + "-conv2T", cur), d1);
            g = controller.add(tconv(gz1, name + "-conv1T", cur), gz2);   // + identity
        } else {
            // stride-2 convolutions: expand the gradient into the even positions of the previous
            // stage's blocks, then convolve there, one half of the channels at a time
            const S128Stage& prev = S128_STAGES[b.s - 1];
            int steps = 0;
            while ((1 << (steps + 1)) <= prev.img_width / 2) steps++;
            g = boot_full(g, 4 + (2 + steps) + 2);              // mult, conv, mult, expand, conv
            Ctxt gz2 = controller.mult(g, d2);
            Ctxt gz1 = controller.mult(tconv(gz2, name + "-conv2T", cur), d1);
            Ctxt q = tconv(gz2, name + "dxT", cur);             // shortcut, transposed before expanding
            Ctxt e0 = controller.expand_pack(gz1, prev.C, prev.img_width, prev.img_width, prev.nslots);
            Ctxt e1 = controller.expand_pack(controller.rotate(gz1, prev.C * cur.block), prev.C,
                                             prev.img_width, prev.img_width, prev.nslots);
            Ctxt eq = controller.expand_pack(q, prev.C, prev.img_width, prev.img_width, prev.nslots);
            g = controller.add(controller.add(tconv(e0, name + "-conv1T-h0", prev),
                                              tconv(e1, name + "-conv1T-h1", prev)), eq);
        }
        dbg128(name + ":grad at input", g);
        grads[i] = g;
    }

    // ---- Layer-CAM at the input of every crossed block: ReLU of the per-channel-scaled gradient
    //      (packed) with the polynomial's offset p(0) removed, times the stored activation corrected
    //      by c_k, summed over channels
    vector<vector<double>> sig;
    for (auto& b : xai.blocks)
        sig.push_back(read_values_from_file(controller.weights_dir + "xai-sigma-in" + to_string(b.j) + ".bin"));
    packed_eval_all(grads, sig, [](const Ctxt& c) { return controller.relu_centered(c, verbose > 1); });
    for (size_t i = 0; i < xai.blocks.size(); i++) {
        const XaiBlock& b = xai.blocks[i];
        const S128Stage& in = b.down ? S128_STAGES[b.s - 1] : S128_STAGES[b.s];
        Ctxt a = controller.mult(b.ain, controller.encode(
            read_values_from_file(controller.weights_dir + "xai-a-in" + to_string(b.j) + ".bin"),
            b.ain->GetLevel(), in.nslots));
        write_map(tag + "_in" + to_string(b.j) + ".txt", channel_map(grads[i], a, in.block, in.C));
    }
    cout << "  Layer-CAM at the input of blocks " << xai.blocks.front().j << ".." << xai.blocks.back().j
         << " done; maps in " << tag << "_*.txt" << endl;
}

void executeResNet20_s128() {
    if (s128_weights.empty()) s128_weights = "../weights_s128/";
    controller.weights_dir = s128_weights;
    const int n = read_s128_blocks(controller.weights_dir);
    const int depth = 6 * n + 2;
    xai.on = (s128_xai_class != -2);
    if (xai.on) {
        ifstream xf(controller.weights_dir + "xai.txt");
        string key;
        if (xf >> key >> xai.stop && key == "stop") {
        } else {
            cerr << "missing " << controller.weights_dir << "xai.txt (export with the XAI weights)" << endl;
            exit(1);
        }
        if (s128_xai_stop > xai.stop) xai.stop = s128_xai_stop;   // a shorter backward pass only
    }
    if (input_filename.empty()) input_filename = "../inputs/cxr.png";
    cout << "s128 (128x128 CXR-14) encrypted ResNet-" << depth << " on " << GREEN_TEXT << input_filename
         << RESET_COLOR << "  (weights " << controller.weights_dir << ")" << endl;
    controller.relu_degree = s128_relu_degree;                // overrides the context file (keys_er20: 59)
    const int D = get_relu_depth(controller.relu_degree);
    if (D <= 0) {
        cerr << "unsupported ReLU degree " << controller.relu_degree << endl;
        exit(1);
    }
    set_s128_reserves(D);
    printf("CONFIG: circuit_depth=%d  BTS=%s  relu=deg-%d (depth %d)  reserves fork/join/down/pre-relu=%d/%d/%d/%d"
           "  slots=%u  W=%d\n",
           controller.circuit_depth,
           (controller.circuit_depth >= 40 ? "Meta-BTS EvalBootstrap(ct,2,10)" : "*** SINGLE-BTS ***"),
           controller.relu_degree, D, S128_RES_FORK, S128_RES_JOIN, S128_RES_DOWN, S128_RES_PRE_RELU,
           (unsigned)S128_SLOTS, S128_W);
    fflush(stdout);

    vector<double> img = read_image_polyphase(input_filename.c_str());
    if (img.empty()) return;
    Ctxt in = controller.encrypt(img, controller.circuit_depth - 4 - get_relu_depth(controller.relu_degree), 65536);

    // ---- ON-THE-FLY KEYGEN: one FULL-SLOT (65536) bootstrap set + one rotation set for every stage.
    // Rotation keys are slot-agnostic (EvalRotateKeyGen takes no slot count), and the full-slot bootstrap
    // set serves every stage via boot_full(), so nothing is serialized and nothing is swapped.
    // The set depends only on the stage geometry, so it is the same at every depth.
    vector<int> rk;
    for (int s = 0; s < 3; s++) {
        const S128Stage& g = S128_STAGES[s];
        const int w = g.img_width;
        for (int r : {1, -1, w, -w, w - 1, -(w - 1), w + 1, -(w + 1)}) rk.push_back(r);
        for (int k = 1; k < g.C; k++) rk.push_back(-g.block * k);       // channel reduction
        if (s > 0) {                                                    // downsampling into stage s
            const S128Stage& p = S128_STAGES[s - 1];
            for (int r : FHEController::down_rotations(p.C, p.img_width, p.img_width, S128_SLOTS))
                rk.push_back(r);
        }
    }
    for (int p = 1; p <= 32768; p <<= 1) { rk.push_back(p); rk.push_back(-p); }  // head + replication
    rk.push_back(-15);                                          // repeat(.,16) = rot(rotsum(.,16), -15)
    for (int r : FHEController::expand_rotations(32, 32, 32)) rk.push_back(r);    // XAI: backward expand
    for (int r : FHEController::expand_rotations(16, 64, 64)) rk.push_back(r);
    sort(rk.begin(), rk.end()); rk.erase(unique(rk.begin(), rk.end()), rk.end());
    rk.erase(remove(rk.begin(), rk.end(), 0), rk.end());
    if (getenv("KEYSIZE")) {
        // Key material of the s128 network without running it: the bootstrap set, then the rotation set,
        // counted in the automorphism-key map and sized by serializing into a byte counter (no disk).
        struct Counter : std::streambuf {
            size_t n = 0;
            int_type overflow(int_type c) override { n++; return c; }
            std::streamsize xsputn(const char*, std::streamsize k) override { n += k; return k; }
        };
        auto serialized = [](auto&& write) {
            Counter cnt;
            std::ostream os(&cnt);
            write(os);
            return cnt.n / 1e9;
        };
        const string tag = controller.secret_key()->GetKeyTag();
        auto keys = [&]() { return controller.crypto_context()->GetEvalAutomorphismKeyMap(tag).size(); };
        auto rot_gb = [&]() {
            return serialized([&](std::ostream& os) {
                controller.crypto_context()->SerializeEvalAutomorphismKey(os, SerType::BINARY);
            });
        };
        auto rss_gb = []() {
            struct rusage u;
            getrusage(RUSAGE_SELF, &u);
            return u.ru_maxrss / 1e6;
        };
        double mult_gb = serialized([&](std::ostream& os) {
            controller.crypto_context()->SerializeEvalMultKey(os, SerType::BINARY);
        });
        printf("  ring 2^%d, multiplicative depth %d, towers %d, relinearization key %.3f GB\n",
               (int)log2(controller.crypto_context()->GetRingDimension()), controller.circuit_depth,
               (int)controller.crypto_context()->GetCryptoParameters()->GetElementParams()->GetParams().size(), mult_gb);
        {
            // log2 of Q and of the key-switching modulus QP, for the security check against the HE standard
            auto cp = std::dynamic_pointer_cast<CryptoParametersRNS>(controller.crypto_context()->GetCryptoParameters());
            const double logQ = cp->GetElementParams()->GetModulus().ConvertToLongDouble() > 0
                                    ? log2(cp->GetElementParams()->GetModulus().ConvertToLongDouble()) : 0.0;
            const double logQP = log2(cp->GetParamsQP()->GetModulus().ConvertToLongDouble());
            printf("  log2 Q = %.1f, log2 QP = %.1f, P towers %d, secret %s\n", logQ, logQP,
                   (int)cp->GetParamsP()->GetParams().size(),
                   cp->GetSecretKeyDist() == SPARSE_TERNARY ? "sparse ternary" : "uniform ternary");
            fflush(stdout);
            if (string(getenv("KEYSIZE")) == "2") return;
        }
        controller.generate_bootstrapping_keys(S128_SLOTS);
        const size_t nb = keys();
        const double gb = rot_gb();
        printf("  bootstrap set (%d slots): %zu automorphism keys, %.2f GB (%.3f GB per key)\n",
               (int)S128_SLOTS, nb, gb, gb / nb);
        fflush(stdout);
        controller.generate_rotation_keys(rk, false, "");
        const size_t nt = keys();
        const double gt = rot_gb();
        printf("  + %zu network rotation offsets: %zu keys in total (%zu shared with bootstrapping), %.2f GB\n",
               rk.size(), nt, nb + rk.size() - nt, gt);
        printf("  peak resident memory %.1f GB\n", rss_gb());
        return;
    }
    cout << "generating " << rk.size() << " rotation keys + bootstrap keys @" << S128_SLOTS << " slots..." << endl;
    auto kstart = start_time();
    controller.generate_bootstrapping_and_rotation_keys(rk, S128_SLOTS, false, "");
    print_duration(kstart, "keygen (on the fly, no serialization)");

    auto start = start_time();

    const S128Stage& g0 = S128_STAGES[0];
    Ctxt x = controller.convbn_par_named(in, "conv1bn1", g0.img_width, g0.C, g0.block, g0.nslots,
                                         1.0, S128_W);
    dbg128("conv1bn1(stem)", x);
    x = boot_full(x, S128_RES_PRE_RELU);                       // gated boot before the stem ReLU
    x = controller.relu(x, 1.0, verbose > 1);                  // stem: 3x128^2 -> 16x64^2
    dbg128("conv1bn1(stem):relu", x);

    for (int s = 0; s < 3; s++) {
        const S128Stage& g = S128_STAGES[s];
        for (int b = 0; b < n; b++) {
            const string name = "layer" + to_string(s * n + b + 1);   // global block index
            if (s > 0 && b == 0) {
                const S128Stage& p = S128_STAGES[s - 1];
                x = downsample_block_s128(x, name, s * n + b + 1, s, p.img_width, p.C, p.block, p.nslots);
            } else {
                x = residual_block_s128(x, name, s * n + b + 1, s, g.img_width, g.C, g.block, g.nslots);
            }
        }
    }

    Serial::SerializeToFile("../checkpoints/s128_r" + to_string(depth) + "_layer3.bin", x, SerType::BINARY);
    xai.A3 = x;
    final_layer_s128(x);
    print_duration_yellow(start, "s128 evaluation took: ");
    cout << "TOTAL BOOTSTRAPS (actual, gated): " << g_er20_boots << endl;

    if (xai.on) {
        const int cls = (s128_xai_class >= 0) ? s128_xai_class : s128_top;
        const int boots0 = g_er20_boots;
        auto xstart = start_time();
        xai_round2_s128(n, depth, cls);
        print_duration_yellow(xstart, "XAI round 2 took: ");
        cout << "XAI BOOTSTRAPS (round 2): " << g_er20_boots - boots0 << endl;
    }
}

Ctxt initial_layer(const Ctxt& in) {
    double scale = 0.90;

    Ctxt res = controller.convbn_initial(in, scale, verbose > 1);
    res = controller.relu(res, scale, verbose > 1);

    return res;
}

Ctxt final_layer(const Ctxt& in) {

    controller.num_slots = 4096;

    Ptxt weight = controller.encode(read_fc_weight("../weights/fc.bin"), in->GetLevel(), controller.num_slots);

    Ctxt res = controller.rotsum(in, 64);
    res = controller.mult(res, controller.mask_mod(64, res->GetLevel(), 1.0 / 64.0));

    // 10 repetitions are needed; 16 are used because repeat() doubles at each step
    res = controller.repeat(res, 16);
    res = controller.mult(res, weight);
    res = controller.rotsum_padded(res, 64);

    if (verbose >= 0) {
        cout << "Decrypting the output..." << endl;
        controller.print(res, 10, "Output: ");
    }

    vector<double> clear_result = controller.decrypt_tovector(res, 10);

    //Index of the max element
    auto max_element_iterator = std::max_element(clear_result.begin(), clear_result.end());
    int index_max = distance(clear_result.begin(), max_element_iterator);

    if (verbose >= 0) {
        cout << "The input image is classified as " << YELLOW_TEXT << utils::get_class(index_max) << RESET_COLOR << "" << endl;
        cout << "The index of max element is " << YELLOW_TEXT << index_max << RESET_COLOR << "" << endl;
        if (plain) {
            string command = "python3 ../src/plain/script.py \"" + input_filename + "\"";
            int return_sys = system(command.c_str());
            if (return_sys == 1) {
                cout << "There was an error launching src/plain/script.py. Run it from Python in order to debug it." << endl;
            }
        }
    }


    return res;
}

Ctxt layer3(const Ctxt& in) {
    double scaleSx = 0.63;
    double scaleDx = 0.40;

    bool timing = verbose > 1;

    if (verbose > 1) cout << "---Start: Layer3 - Block 1---" << endl;
    auto start = start_time();
    Ctxt boot_in = boot16k(in, RES_DOWN_CIF);

    vector<Ctxt> res1sx = controller.convbn3264sx(boot_in, 7, 1, scaleSx, timing);
    vector<Ctxt> res1dx = controller.convbn3264dx(boot_in, 7, 1, scaleDx, timing);


    // compact, then merge (as in layer2)
    Ctxt fullpackSx = controller.merge_two(controller.compact_pack(res1sx[0], 32, 16, 16, 8192),
                                           controller.compact_pack(res1sx[1], 32, 16, 16, 8192), 2048, 8192);
    Ctxt fullpackDx = controller.merge_two(controller.compact_pack(res1dx[0], 32, 16, 16, 8192),
                                           controller.compact_pack(res1dx[1], 32, 16, 16, 8192), 2048, 8192);
    res1sx.clear();
    res1dx.clear();


    controller.num_slots = 4096;

    fullpackSx = controller.relu(fullpackSx, scaleSx, timing);
    fullpackSx = controller.convbn3(fullpackSx, 7, 2, scaleDx, timing);
    Ctxt res1 = controller.add(fullpackSx, fullpackDx);
    res1 = boot16k(res1, RES_JOIN);   // post-join: only a ReLU follows
    res1 = controller.relu(res1, scaleDx, timing);
    if (verbose > 1) print_duration(start, "Total");
    if (verbose > 1) cout << "---End  : Layer3 - Block 1---" << endl;

    double scale = 0.57;


    if (verbose > 1) cout << "---Start: Layer3 - Block 2---" << endl;
    start = start_time();
    Ctxt res2;
    Ctxt x8 = boot16k(res1);          // depth check before the block
    res2 = controller.convbn3(x8, 8, 1, scale, timing);
    res2 = controller.relu(res2, scale, timing);

    scale = 0.33;

    res2 = controller.convbn3(res2, 8, 2, scale, timing);
    res2 = controller.add(res2, controller.mult(x8, scale));
    res2 = boot16k(res2, RES_JOIN);   // post-join: only a ReLU follows
    res2 = controller.relu(res2, scale, timing);
    if (verbose > 1) print_duration(start, "Total");
    if (verbose > 1) cout << "---End  : Layer3 - Block 2---" << endl;

    scale = 0.69;

    if (verbose > 1) cout << "---Start: Layer3 - Block 3---" << endl;
    start = start_time();
    Ctxt res3;

    Ctxt x9 = boot16k(res2);          // depth check before the block
    res3 = controller.convbn3(x9, 9, 1, scale, timing);
    res3 = controller.relu(res3, scale, timing);

    scale = 0.1;

    res3 = controller.convbn3(res3, 9, 2, scale, timing);
    res3 = controller.add(res3, controller.mult(x9, scale));
    res3 = boot16k(res3, RES_JOIN);   // post-join: only a ReLU follows
    res3 = controller.relu(res3, scale, timing);

    if (verbose > 1) print_duration(start, "Total");
    if (verbose > 1) cout << "---End  : Layer3 - Block 3---" << endl;


    return res3;
}

Ctxt layer2(const Ctxt& in) {

    double scaleSx = 0.57;
    double scaleDx = 0.40;


    bool timing = verbose > 1;

    if (verbose > 1) cout << "---Start: Layer2 - Block 1---" << endl;
    auto start = start_time();
    Ctxt boot_in = boot16k(in, RES_DOWN_CIF);

    vector<Ctxt> res1sx = controller.convbn1632sx(boot_in, 4, 1, scaleSx, timing);

    vector<Ctxt> res1dx = controller.convbn1632dx(boot_in, 4, 1, scaleDx, timing);



    // compact, then merge (stays within the 16384-slot bootstrap key set)
    Ctxt fullpackSx = controller.merge_two(controller.compact_pack(res1sx[0], 16, 32, 32, 16384),
                                           controller.compact_pack(res1sx[1], 16, 32, 32, 16384), 4096, 16384);
    Ctxt fullpackDx = controller.merge_two(controller.compact_pack(res1dx[0], 16, 32, 32, 16384),
                                           controller.compact_pack(res1dx[1], 16, 32, 32, 16384), 4096, 16384);


    res1sx.clear();
    res1dx.clear();


    controller.num_slots = 8192;

    fullpackSx = controller.relu(fullpackSx, scaleSx, timing);

    // use the scale of the right branch, since the two branches are added
    fullpackSx = controller.convbn2(fullpackSx, 4, 2, scaleDx, timing);
    Ctxt res1 = controller.add(fullpackSx, fullpackDx);
    res1 = boot16k(res1, RES_JOIN);   // post-join: only a ReLU follows
    res1 = controller.relu(res1, scaleDx, timing);
    if (verbose > 1) print_duration(start, "Total");
    if (verbose > 1) cout << "---End  : Layer2 - Block 1---" << endl;

    double scale = 0.76;

    if (verbose > 1) cout << "---Start: Layer2 - Block 2---" << endl;
    start = start_time();
    Ctxt res2;
    Ctxt x5 = boot16k(res1);          // depth check before the block
    res2 = controller.convbn2(x5, 5, 1, scale, timing);
    res2 = controller.relu(res2, scale, timing);

    scale = 0.37;

    res2 = controller.convbn2(res2, 5, 2, scale, timing);
    res2 = controller.add(res2, controller.mult(x5, scale));
    res2 = boot16k(res2, RES_JOIN);   // post-join: only a ReLU follows
    res2 = controller.relu(res2, scale, timing);
    if (verbose > 1) print_duration(start, "Total");
    if (verbose > 1) cout << "---End  : Layer2 - Block 2---" << endl;

    scale = 0.63;

    if (verbose > 1) cout << "---Start: Layer2 - Block 3---" << endl;
    start = start_time();
    Ctxt res3;
    Ctxt x6 = boot16k(res2);          // depth check before the block
    res3 = controller.convbn2(x6, 6, 1, scale, timing);
    res3 = controller.relu(res3, scale, timing);
  
    scale = 0.25;

    res3 = controller.convbn2(res3, 6, 2, scale, timing);
    res3 = controller.add(res3, controller.mult(x6, scale));
    res3 = boot16k(res3, RES_JOIN);   // post-join: only a ReLU follows
    res3 = controller.relu(res3, scale, timing);
    if (verbose > 1) print_duration(start, "Total");
    if (verbose > 1) cout << "---End  : Layer2 - Block 3---" << endl;

    return res3;
}

Ctxt layer1(const Ctxt& in) {
    bool timing = verbose > 1;
    double scale = 1.00;

    if (verbose > 1) cout << "---Start: Layer1 - Block 1---" << endl;
    auto start = start_time();
    // Refresh the block input once, so that the identity path is also at a low level. Otherwise the
    // identity stays near the stem's level, and the addition aligns the convolution path to that
    // higher level, which forces an extra bootstrap.
    Ctxt x = boot16k(in);
    Ctxt res1;
    res1 = controller.convbn(x, 1, 1, scale, timing);
    res1 = controller.relu(res1, scale, timing);

    scale = 0.52;

    res1 = controller.convbn(res1, 1, 2, scale, timing);
    res1 = controller.add(res1, controller.mult(x, scale));
    res1 = controller.relu(res1, scale, timing);
    if (verbose > 1) print_duration(start, "Total");
    if (verbose > 1) cout << "---End  : Layer1 - Block 1---" << endl;

    scale = 0.55;


    if (verbose > 1) cout << "---Start: Layer1 - Block 2---" << endl;
    start = start_time();
    Ctxt x2 = boot16k(res1);          // depth check before the block; also refreshes the identity
    Ctxt res2;
    res2 = controller.convbn(x2, 2, 1, scale, timing);
    res2 = controller.relu(res2, scale, timing);

    scale = 0.36;

    res2 = controller.convbn(res2, 2, 2, scale, timing);
    res2 = controller.add(res2, controller.mult(x2, scale));
    res2 = boot16k(res2, RES_JOIN);   // post-join: only a ReLU follows
    res2 = controller.relu(res2, scale, timing);
    if (verbose > 1) print_duration(start, "Total");
    if (verbose > 1) cout << "---End  : Layer1 - Block 2---" << endl;
  
    scale = 0.63;

    if (verbose > 1) cout << "---Start: Layer1 - Block 3---" << endl;
    start = start_time();
    Ctxt x3 = boot16k(res2);          // depth check before the block
    Ctxt res3;
    res3 = controller.convbn(x3, 3, 1, scale, timing);
    res3 = controller.relu(res3, scale, timing);

    scale = 0.42;
  
    res3 = controller.convbn(res3, 3, 2, scale, timing);
    res3 = controller.add(res3, controller.mult(x3, scale));
    res3 = boot16k(res3, RES_JOIN);   // post-join: only a ReLU follows
    res3 = controller.relu(res3, scale, timing);

    if (verbose > 1) print_duration(start, "Total");
    if (verbose > 1) cout << "---End  : Layer1 - Block 3---" << endl;

    return res3;
}

void check_arguments(int argc, char *argv[]) {
    generate_context = -1;
    verbose = 0;

    for (int i = 1; i < argc; ++i) {
        // check the "verbose" option first
        if (string(argv[i]) == "verbose") {
            if (i + 1 < argc) { // an argument must follow "input"
                verbose = atoi(argv[i + 1]);
            }
        }
    }


    for (int i = 1; i < argc; ++i) {
        if (string(argv[i]) == "load_keys") {
            if (i + 1 < argc) {
                if (string(argv[i + 1]) == "5")
                    controller.parameters_folder = "keys_er20";
                else if (string(argv[i + 1]) == "6")
                    controller.parameters_folder = "keys_s128";
                else
                    controller.parameters_folder = "keys_exp" + string(argv[i + 1]);
                if (verbose > 1) cout << "Context folder set to: \"" << controller.parameters_folder << "\"." << endl;
                generate_context = 0;
            }
        }

        if (string(argv[i]) == "test") {
            test = true;
        }

        if (string(argv[i]) == "gradcam") {
            run_gradcam = true;
        }

        if (string(argv[i]) == "s128") {
            run_s128 = true;
        }

        if (string(argv[i]) == "generate_keys") {
            if (i + 1 < argc) {
                string folder = "";
                if (string(argv[i+1]) == "1") {
                    folder = "keys_exp1";
                    generate_context = 1;
                } else if (string(argv[i+1]) == "2") {
                    folder = "keys_exp2";
                    generate_context = 2;
                } else if (string(argv[i+1]) == "3") {
                    folder = "keys_exp3";
                    generate_context = 3;
                } else if (string(argv[i+1]) == "4") {
                    folder = "keys_exp4";
                    generate_context = 4;
                } else if (string(argv[i+1]) == "5") {
                    folder = "keys_er20";        // ER20: separate folder, deep budget at logN17
                    generate_context = 5;
                } else if (string(argv[i+1]) == "6") {
                    folder = "keys_s128";        // s128 CXR-14: 65536/32768/16384-slot key sets
                    generate_context = 6;
                } else {
                    cerr << "Set a proper value for 'generate_keys'. For instance, use '1'. Check the README.md" << endl;
                    exit(1);
                }

                struct stat sb;
                if (stat(("../" + folder).c_str(), &sb) == 0) {
                    cerr << "The keys folder \"" << folder << "\" already exists, I will abort.";
                    exit(1);
                }
                else {
                    mkdir(("../" + folder).c_str(), 0777);
                }

                controller.parameters_folder = folder;
                if (verbose > 1) cout << "Context folder set to: \"" << controller.parameters_folder << "\"." << endl;
            }
        }
        if (string(argv[i]) == "xai") {
            if (i + 1 < argc) s128_xai_class = (string(argv[i + 1]) == "top") ? -1 : atoi(argv[i + 1]);
        }
        if (string(argv[i]) == "xaistop") {
            if (i + 1 < argc) s128_xai_stop = atoi(argv[i + 1]);
        }
        if (string(argv[i]) == "relu") {
            if (i + 1 < argc) s128_relu_degree = atoi(argv[i + 1]);
        }
        if (string(argv[i]) == "weights") {
            if (i + 1 < argc) {
                // relative paths are taken from the repository root (the binary runs in build/)
                s128_weights = (argv[i + 1][0] == '/' ? "" : "../") + string(argv[i + 1]);
                if (s128_weights.back() != '/') s128_weights += "/";
            }
        }
        if (string(argv[i]) == "input") {
            if (i + 1 < argc) {
                input_filename = (argv[i + 1][0] == '/' ? "" : "../") + string(argv[i + 1]);
                if (verbose > 1) cout << "Input image set to: \"" << input_filename << "\"." << endl;
            }
        }

        if (string(argv[i]) == "plain") {
            plain = true;
        }

    }

}

vector<double> read_image(const char *filename) {
    int width = 32;
    int height = 32;
    int channels = 3;
    unsigned char* image_data = stbi_load(filename, &width, &height, &channels, 0);

    if (!image_data) {
        cerr << "Could not load the image in " << filename << endl;
        return vector<double>();
    }

    vector<double> imageVector;
    imageVector.reserve(width * height * channels);

    for (int i = 0; i < width * height; ++i) {
        //Channel R
        imageVector.push_back(static_cast<double>(image_data[3 * i]) / 255.0f);
    }
    for (int i = 0; i < width * height; ++i) {
        //Channel G
        imageVector.push_back(static_cast<double>(image_data[1 + 3 * i]) / 255.0f);
    }
    for (int i = 0; i < width * height; ++i) {
        //Channel B
        imageVector.push_back(static_cast<double>(image_data[2 + 3 * i]) / 255.0f);
    }

    stbi_image_free(image_data);

    return imageVector;
}