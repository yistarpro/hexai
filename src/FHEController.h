//
// Created by Lorenzo on 24/10/23.
//

#ifndef PAPERRESNET_FHECONTROLLER_H
#define PAPERRESNET_FHECONTROLLER_H

#include "openfhe.h"
#include "ciphertext-ser.h"
#include "scheme/ckksrns/ckksrns-ser.h"
#include "ciphertext-ser.h"
#include "cryptocontext-ser.h"
#include "key/key-ser.h"
#include <thread>

#include "Utils.h"

using namespace lbcrypto;
using namespace std;
using namespace std::chrono;

using namespace utils;

using Ptxt = Plaintext;
using Ctxt = Ciphertext<DCRTPoly>;

class FHEController {
    CryptoContext<DCRTPoly> context;

public:
    int circuit_depth;
    int num_slots;
    int er20_width = 0;
    // Gate reserve: bootstrap when level >= circuit_depth - boot_reserve. Must cover the depth of
    // whatever follows before the next gate. 2+d for a regular fork, 3+compact+d for a downsample
    // fork, d for a post-join gate (d = ReLU depth).
    int boot_reserve = 8;   // 0 = LowMem serial convbn; >0 = ER20 parallel conv with this many threads

    FHEController() {}

    /*
     * Context generating/loading stuff
     */
    void generate_context(bool serialize = false);
    void generate_context(int log_ring, int log_scale, int log_primes, int digits_hks, int cts_levels, int stc_levels, int relu_deg, bool serialize = false, bool deep = false);
    void load_context(bool verbose = true);
    void test_context();

    /*
     * Generating bootstrapping and rotation keys stuff
     */
    void generate_bootstrapping_keys(int bootstrap_slots);
    void generate_rotation_keys(vector<int> rotations, bool serialize = false, string filename = "");
    void generate_bootstrapping_and_rotation_keys(vector<int> rotations,
                                                  int bootstrap_slots,
                                                  bool serialize,
                                                  const string& filename);


    void clear_bootstrapping_and_rotation_keys(int bootstrap_num_slots);
    void clear_rotation_keys();
    void clear_context(int bootstrapping_key_slots);


    /*
     * CKKS Encoding/Decoding/Encryption/Decryption
     */
    Ptxt encode(const vector<double>& vec, int level, int plaintext_num_slots);
    Ptxt encode(double val, int level, int plaintext_num_slots);
    Ctxt encrypt(const vector<double>& vec, int level = 0, int plaintext_num_slots = 0);
    Ptxt decrypt(const Ctxt& c);
    vector<double> decrypt_tovector(const Ctxt& c, int slots);


    /*
     * Homomorphic operations
     */
    Ctxt add(const Ctxt& c1, const Ctxt& c2);
    Ctxt mult(const Ctxt& c, double d);
    Ctxt mult(const Ctxt& c, const Ptxt& p);
    Ctxt mult(const Ctxt& a, const Ctxt& b);                  // ciphertext x ciphertext (relinearized)
    Ctxt rotate(const Ctxt& c, int k);
    Ctxt bootstrap(const Ctxt& c, bool timing = false);
    Ctxt bootstrap(const Ctxt& c, int precision, bool timing = false);
    Ctxt relu(const Ctxt& c, double scale, bool timing = false);

    /*
     * I/O
     */
    void print(const Ctxt& c, int slots = 0, string prefix = "");

    /*
     * Convolutional Neural Network functions
     */
    Ctxt convbn_initial(const Ctxt &in, double scale = 0.5, bool timing = false);
    Ctxt convbn(const Ctxt &in, int layer, int n, double scale = 0.5, bool timing = false);
    Ctxt convbn2(const Ctxt &in, int layer, int n, double scale = 0.5, bool timing = false);
    Ctxt convbn3(const Ctxt &in, int layer, int n, double scale = 0.5, bool timing = false);
    // ER20 parallel conv: 8 independent kernel rotations + parallel channel reduction.
    // Covers convbn/convbn2/convbn3 via (img_width, Cout, stride, nslots). width=parallel threads.
    Ctxt convbn_par(const Ctxt &in, int layer, int n, int img_width, int Cout, int stride,
                    int nslots, double scale = 0.5, int width = 16, bool timing = false);
    vector<Ctxt> convbn1632sx(const Ctxt &in, int layer, int n, double scale = 0.5, bool timing = false);
    vector<Ctxt> convbn1632dx(const Ctxt &in, int layer, int n, double scale = 0.5, bool timing = false);
    vector<Ctxt> convbn3264sx(const Ctxt &in, int layer, int n, double scale = 0.5, bool timing = false);
    vector<Ctxt> convbn3264dx(const Ctxt &in, int layer, int n, double scale = 0.5, bool timing = false);


    Ctxt rotsum(const Ctxt &in, int slots);
    Ctxt rotsum_padded(const Ctxt &in, int slots);

    Ctxt repeat(const Ctxt &in, int slots);

    // Sum `nblocks` blocks spaced `stride` apart into block 0 (log-depth). Unlike rotsum_padded,
    // the stride and the block count are independent -- needed when spatial != fc block size.
    Ctxt rotsum_blocks(const Ctxt &in, int stride, int nblocks);

    // ---------------- s128 (128x128 CXR-14) generalized building blocks ----------------
    // Weight directory; the s128 network points this at "../weights_s128/".
    std::string weights_dir = "../weights/";

    // convbn_par with an explicit file stem (e.g. "conv1bn1" for the stem, "layer5-conv1bn1").
    // block = spatial slots per channel; nslots = ciphertext slots in use.
    Ctxt convbn_par_named(const Ctxt &in, const std::string &stem_name, int img_width, int Cout,
                          int block, int nslots, double scale, int width, bool timing = false);

    // Downsample conv Cin -> 2*Cin evaluated at FULL input resolution (weights carry the stride-2
    // mask). Returns the two half-channel ciphertexts, as convbn1632sx/convbn3264sx do.
    // is1x1 = true for the "dx" shortcut branch (centre tap only, no rotations).
    std::vector<Ctxt> convbn_par_down(const Ctxt &in, const std::string &stem_name, int img_width,
                                      int Cin, int block, int nslots, double scale, int width,
                                      bool is1x1 = false, bool timing = false);

    // Generalized compaction: C blocks of HxW (nonzero only at even r,c) -> C blocks of (H/2)x(W/2),
    // left in the first C*(H/2)*(W/2) slots with residue above, still viewed at nslots.
    // Its output is only valid as input to merge_two, which masks the residue and fixes periodicity.
    Ctxt compact_pack(const Ctxt &c, int C, int H, int W, int nslots, bool timing = false);

    // Concatenate two compact_pack outputs (n data slots each, viewed at nslots) into one
    // 2n-slot ciphertext (a | b).
    Ctxt merge_two(const Ctxt &a, const Ctxt &b, int n, int nslots);

    // Downsampling repack of the two convolution halves (Cin channels of HxW each) into 2*Cin
    // channels of (H/2)x(W/2). Compacts before merging only when the merged pair would exceed `full`.
    Ctxt down_repack(const Ctxt &a, const Ctxt &b, int Cin, int H, int W, int full);
    static std::vector<int> down_rotations(int Cin, int H, int W, int full);

    // Inverse of compact_pack (used by the encrypted backward pass): C channels of (H/2)x(W/2) packed
    // contiguously in the first C*(H/2)*(W/2) slots -> C channels of HxW blocks with each value at the
    // even (row, column) position it came from and zeros elsewhere, viewed at nslots. Costs
    // 2 + log2(W/2) levels: channel unpack, row spread, and one masked shift per bit of the column.
    Ctxt expand_pack(const Ctxt &c, int C, int H, int W, int nslots, bool timing = false);
    static std::vector<int> expand_rotations(int C, int H, int W);

    // Derivative of the ReLU polynomial evaluated by relu(.., 1.0): its Chebyshev series differentiated
    // term by term (degree relu_degree - 1), i.e. the exact derivative of the activation the encrypted
    // forward pass computed.
    Ctxt relu_derivative(const Ctxt &c, bool timing = false);
    // relu(c, 1.0) - p(0): the ReLU polynomial with its offset at 0 removed (no level), for the gradient
    // ReLU of Layer-CAM
    Ctxt relu_centered(const Ctxt &c, bool timing = false);
    double relu_at_zero();
    CryptoContext<DCRTPoly> crypto_context() const { return context; }
    PrivateKey<DCRTPoly> secret_key() const { return key_pair.secretKey; }

    // Rotation indices required by compact_pack / merge_two for one stage.
    static std::vector<int> compact_rotations(int C, int H, int W);

    // Encrypted CAM (last-layer Grad-CAM). heatmap_c = Σ_k w^c_k · A^k using the FC weights.
    // lastconv = num_channels contiguous blocks of `spatial` slots. Returns num_classes maps
    // (spatial values each). ReLU/normalize/upsample are done client-side after decryption.
    std::vector<std::vector<double>> gradcam(const Ctxt& lastconv, int num_classes, int num_channels, int spatial);



    /*
     * Masking things
     */
    Ptxt mask_from_to(int from, int to, int level);

    Ptxt mask_mod(int n, int level, double custom_val);

    void bootstrap_precision(const Ctxt& c);

    int relu_degree = 119;
    string parameters_folder = "NO_FOLDER";

private:
    KeyPair<DCRTPoly> key_pair;
    vector<uint32_t> level_budget = {4, 4};


};


#endif //PAPERRESNET_FHECONTROLLER_H
