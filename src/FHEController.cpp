//
// Created by Lorenzo on 24/10/23.
//

#include "FHEController.h"
#include "math/chebyshev.h"

void FHEController::generate_context(bool serialize) {
    CCParams<CryptoContextCKKSRNS> parameters;

    num_slots = 1 << 14;

    parameters.SetSecretKeyDist(SPARSE_TERNARY);
    //parameters.SetSecurityLevel(lbcrypto::HEStd_128_classic);
    parameters.SetSecurityLevel(lbcrypto::HEStd_NotSet);
    parameters.SetNumLargeDigits(3); // d_num: fewer digits increase log QP, more digits increase memory
    parameters.SetRingDim(1 << 16);
    parameters.SetBatchSize(num_slots);

    level_budget = {4, 4};

    ScalingTechnique rescaleTech = FLEXIBLEAUTO;

    // firstMod 55 or 56 gives a bootstrap precision of 8.6 bits
    int dcrtBits               = 47;
    int firstMod               = 52; // bootstrap precision by firstMod: 45: 4.x, 48: 7.84, 51: 8.07 bits

    parameters.SetScalingModSize(dcrtBits);
    parameters.SetScalingTechnique(rescaleTech);
    parameters.SetFirstModSize(firstMod);

    uint32_t approxBootstrapDepth = 4 + 4;

    uint32_t levelsUsedBeforeBootstrap = 10;

    circuit_depth = levelsUsedBeforeBootstrap + FHECKKSRNS::GetBootstrapDepth(approxBootstrapDepth, level_budget, SPARSE_TERNARY);

    cout << endl << "Ciphertexts depth: " << circuit_depth << ", available multiplications: " << levelsUsedBeforeBootstrap - 2 << endl;

    parameters.SetMultiplicativeDepth(circuit_depth);

    context = GenCryptoContext(parameters);

    cout << "Context built, generating keys..." << endl;

    context->Enable(PKE);
    context->Enable(KEYSWITCH);
    context->Enable(LEVELEDSHE);
    context->Enable(ADVANCEDSHE);
    context->Enable(FHE);

    key_pair = context->KeyGen();

    context->EvalMultKeyGen(key_pair.secretKey);

    cout << "Generated." << endl;

    if (!serialize) {
        return;
    }

    cout << "Now serializing keys ..." << endl;

    ofstream multKeyFile("../" + parameters_folder + "/mult-keys.txt", ios::out | ios::binary);
    if (multKeyFile.is_open()) {
        if (!context->SerializeEvalMultKey(multKeyFile, SerType::BINARY)) {
            cerr << "Error writing eval mult keys" << std::endl;
            exit(1);
        }
        cout << "Relinearization Keys have been serialized" << std::endl;
        multKeyFile.close();
    }
    else {
        cerr << "Error serializing EvalMult keys in \"" << "../" + parameters_folder + "/mult-keys.txt" << "\"" << endl;
        exit(1);
    }

    if (!Serial::SerializeToFile("../" + parameters_folder + "/crypto-context.txt", context, SerType::BINARY)) {
        cerr << "Error writing serialization of the crypto context to crypto-context.txt" << endl;
    } else {
        cout << "Crypto Context have been serialized" << std::endl;
    }

    if (!Serial::SerializeToFile("../" + parameters_folder + "/public-key.txt", key_pair.publicKey, SerType::BINARY)) {
        cerr << "Error writing serialization of public key to public-key.txt" << endl;
    } else {
        cout << "Public Key has been serialized" << std::endl;
    }

    if (!Serial::SerializeToFile("../" + parameters_folder + "/secret-key.txt", key_pair.secretKey, SerType::BINARY)) {
        cerr << "Error writing serialization of public key to secret-key.txt" << endl;
    } else {
        cout << "Secret Key has been serialized" << std::endl;
    }
}

void FHEController::generate_context(int log_ring, int log_scale, int log_primes, int digits_hks, int cts_levels,
                                     int stc_levels, int relu_deg, bool serialize, bool deep) {

    CCParams<CryptoContextCKKSRNS> parameters;

    num_slots = 1 << 14;

    parameters.SetSecretKeyDist(SPARSE_TERNARY);
    parameters.SetSecurityLevel(lbcrypto::HEStd_NotSet);
    parameters.SetNumLargeDigits(digits_hks);
    parameters.SetRingDim(1 << log_ring);
    parameters.SetBatchSize(num_slots);

    level_budget = vector<uint32_t>();

    level_budget.push_back(cts_levels);
    level_budget.push_back(stc_levels);

    int dcrtBits = log_primes;
    int firstMod = log_scale;

    parameters.SetScalingModSize(dcrtBits);
    parameters.SetScalingTechnique(FLEXIBLEAUTO);
    parameters.SetFirstModSize(firstMod);

    uint32_t approxBootstrapDepth = 4 + 4; //During EvalRaise, Chebyshev, DoubleAngle

    uint32_t levelsUsedBeforeBootstrap = get_relu_depth(relu_deg) + 3;

    //<relu_degree> is at class-level, <relu_deg> is the input of the function
    relu_degree = relu_deg;

    write_to_file("../" + parameters_folder + "/relu_degree.txt", to_string(relu_deg));
    write_to_file("../" + parameters_folder + "/level_budget.txt", to_string(level_budget[0]) + "," + to_string(level_budget[1]));

    if (deep) {
        // Deep budget: multDepth = 2500-bit modQ / scale, set directly.
        // 128-bit secure only at logN17. dcrtBits = scale.
        circuit_depth = 2500 / dcrtBits;
        cout << endl << "DEEP BUDGET: circuit_depth = 2500/" << dcrtBits << " = " << circuit_depth
             << " (logN" << log_ring << ", budget {" << cts_levels << "," << stc_levels << "})" << endl;
    } else {
        circuit_depth = levelsUsedBeforeBootstrap +
                        FHECKKSRNS::GetBootstrapDepth(approxBootstrapDepth, level_budget, SPARSE_TERNARY);
        cout << endl << "Ciphertexts depth: " << circuit_depth << ", available multiplications: "
             << levelsUsedBeforeBootstrap - 2 << endl;
    }

    // serialize circuit_depth so load_context reads the DEEP value (not the native recompute)
    write_to_file("../" + parameters_folder + "/circuit_depth.txt", to_string(circuit_depth));

    parameters.SetMultiplicativeDepth(circuit_depth);

    context = GenCryptoContext(parameters);

    cout << "Context built, generating keys..." << endl;

    context->Enable(PKE);
    context->Enable(KEYSWITCH);
    context->Enable(LEVELEDSHE);
    context->Enable(ADVANCEDSHE);
    context->Enable(FHE);

    key_pair = context->KeyGen();

    context->EvalMultKeyGen(key_pair.secretKey);

    cout << "Generated." << endl;

    if (!serialize) {
        return;
    }

    cout << "Now serializing keys ..." << endl;

    ofstream multKeyFile("../" + parameters_folder + "/mult-keys.txt", ios::out | ios::binary);
    if (multKeyFile.is_open()) {
        if (!context->SerializeEvalMultKey(multKeyFile, SerType::BINARY)) {
            cerr << "Error writing EvalMult keys" << std::endl;
            exit(1);
        }
        cout << "EvalMult keys have been serialized" << std::endl;
        multKeyFile.close();
    } else {
        cerr << "Error serializing EvalMult keys in \"" << "../" + parameters_folder + "/mult-keys.txt" << "\"" << endl;
        exit(1);
    }

    if (!Serial::SerializeToFile("../" + parameters_folder + "/crypto-context.txt", context, SerType::BINARY)) {
        cerr << "Error writing serialization of the crypto context to crypto-context.txt" << endl;
    } else {
        cout << "Crypto Context have been serialized" << std::endl;
    }

    if (!Serial::SerializeToFile("../" + parameters_folder + "/public-key.txt", key_pair.publicKey, SerType::BINARY)) {
        cerr << "Error writing serialization of public key to public-key.txt" << endl;
    } else {
        cout << "Public Key has been serialized" << std::endl;
    }

    if (!Serial::SerializeToFile("../" + parameters_folder + "/secret-key.txt", key_pair.secretKey, SerType::BINARY)) {
        cerr << "Error writing serialization of public key to secret-key.txt" << endl;
    } else {
        cout << "Secret Key has been serialized" << std::endl;
    }
}

void FHEController::load_context(bool verbose) {
    context->ClearEvalMultKeys();
    context->ClearEvalAutomorphismKeys();

    CryptoContextFactory<lbcrypto::DCRTPoly>::ReleaseAllContexts();

    if (verbose) cout << "Reading serialized context..." << endl;

    if (!Serial::DeserializeFromFile("../" + parameters_folder + "/crypto-context.txt", context, SerType::BINARY)) {
        cerr << "I cannot read serialized data from: " << "../" + parameters_folder + "/crypto-context.txt" << endl;
        exit(1);
    }

    PublicKey<DCRTPoly> clientPublicKey;
    if (!Serial::DeserializeFromFile("../" + parameters_folder + "/public-key.txt", clientPublicKey, SerType::BINARY)) {
        cerr << "I cannot read serialized data from public-key.txt" << endl;
        exit(1);
    }

    PrivateKey<DCRTPoly> serverSecretKey;
    if (!Serial::DeserializeFromFile("../" + parameters_folder + "/secret-key.txt", serverSecretKey, SerType::BINARY)) {
        cerr << "I cannot read serialized data from public-key.txt" << endl;
        exit(1);
    }

    key_pair.publicKey = clientPublicKey;
    key_pair.secretKey = serverSecretKey;

    std::ifstream multKeyIStream("../" + parameters_folder + "/mult-keys.txt", ios::in | ios::binary);
    if (!multKeyIStream.is_open()) {
        cerr << "Cannot read serialization from " << "mult-keys.txt" << endl;
        exit(1);
    }
    if (!context->DeserializeEvalMultKey(multKeyIStream, SerType::BINARY)) {
        cerr << "Could not deserialize eval mult key file" << endl;
        exit(1);
    }

    relu_degree = stoi(read_from_file("../" + parameters_folder + "/relu_degree.txt"));

    //level_budget.txt contains "X, Y", X is at(0), Y is at(2)
    level_budget[0] = read_from_file("../" + parameters_folder + "/level_budget.txt").at(0) - '0';
    level_budget[1] = read_from_file("../" + parameters_folder + "/level_budget.txt").at(2) - '0';

    if (verbose) cout << "CtoS: " << level_budget[0] << ", StoC: " << level_budget[1] << endl;

    uint32_t approxBootstrapDepth = 4 + 4;  

    uint32_t levelsUsedBeforeBootstrap = get_relu_depth(relu_degree) + 3;

    // The deep budget sets circuit_depth = 2500/scale at key generation and serializes it. Read it if
    // present; otherwise use the native formula. The gate and Meta-BTS both depend on circuit_depth >= 40.
    {
        std::ifstream cdf("../" + parameters_folder + "/circuit_depth.txt");
        if (cdf.good()) { cdf >> circuit_depth; }
        else { circuit_depth = levelsUsedBeforeBootstrap + FHECKKSRNS::GetBootstrapDepth(approxBootstrapDepth, level_budget, SPARSE_TERNARY); }
    }

    if (verbose) cout << "Circuit depth: " << circuit_depth << ", available multiplications: " << levelsUsedBeforeBootstrap - 2 << endl;

    num_slots = 1 << 14;
}

void FHEController::test_context() {
    //Testing parameters for Experiment 1

    CCParams<CryptoContextCKKSRNS> parameters;

    num_slots = 1 << 14;

    parameters.SetSecretKeyDist(SPARSE_TERNARY);
    parameters.SetSecurityLevel(lbcrypto::HEStd_128_classic);
    parameters.SetNumLargeDigits(2);
    parameters.SetRingDim(1 << 16);
    parameters.SetBatchSize(num_slots);

    level_budget = {3, 3};

    ScalingTechnique rescaleTech = FLEXIBLEAUTO;
    int dcrtBits               = 47;
    int firstMod               = 52;

    parameters.SetScalingModSize(dcrtBits);
    parameters.SetScalingTechnique(rescaleTech);
    parameters.SetFirstModSize(firstMod);

    uint32_t approxBootstrapDepth = 8;

    uint32_t levelsUsedBeforeBootstrap = get_relu_depth(59) + 3;

    circuit_depth = levelsUsedBeforeBootstrap + FHECKKSRNS::GetBootstrapDepth(approxBootstrapDepth, level_budget, SPARSE_TERNARY);

    parameters.SetMultiplicativeDepth(circuit_depth);

    context = GenCryptoContext(parameters);

    context->Enable(PKE);
    context->Enable(KEYSWITCH);
    context->Enable(LEVELEDSHE);
    context->Enable(ADVANCEDSHE);
    context->Enable(FHE);

    key_pair = context->KeyGen();

    context->EvalMultKeyGen(key_pair.secretKey);

    cout << "Test completed." << endl;
}

void FHEController::generate_bootstrapping_keys(int bootstrap_slots) {
    context->EvalBootstrapSetup(level_budget, {0, 0}, bootstrap_slots);
    context->EvalBootstrapKeyGen(key_pair.secretKey, bootstrap_slots);
}

void FHEController::generate_rotation_keys(vector<int> rotations, bool serialize, std::string filename) {
    if (serialize && filename.size() == 0) {
        cout << "Filename cannot be empty when serializing rotation keys." << endl;
        return;
    }

    context->EvalRotateKeyGen(key_pair.secretKey, rotations);

    if (serialize) {
        ofstream rotationKeyFile("../" + parameters_folder + "/rot_" + filename, ios::out | ios::binary);
        if (rotationKeyFile.is_open()) {
            if (!context->SerializeEvalAutomorphismKey(rotationKeyFile, SerType::BINARY)) {
                cerr << "Error writing rotation keys" << std::endl;
                exit(1);
            }
            cout << "Rotation keys \"" << filename << "\" have been serialized" << std::endl;
        } else {
            cerr << "Error serializing Rotation keys" << "../" + parameters_folder + "/rot_" + filename << std::endl;
            exit(1);
        }
    }
}

void FHEController::generate_bootstrapping_and_rotation_keys(vector<int> rotations, int bootstrap_slots, bool serialize, const string& filename) {
    if (serialize && filename.empty()) {
        cout << "Filename cannot be empty when serializing bootstrapping and rotation keys." << endl;
        return;
    }

    generate_bootstrapping_keys(bootstrap_slots);
    generate_rotation_keys(rotations, serialize, filename);
}

void FHEController::clear_bootstrapping_and_rotation_keys(int bootstrap_num_slots) {
    //This lines would free more or less 1GB or precomputations, but requires access to the GetFHE function

    //FHECKKSRNS* derivedPtr = dynamic_cast<FHECKKSRNS*>(context->GetScheme()->GetFHE().get());
    //derivedPtr->m_bootPrecomMap.erase(bootstrap_num_slots);
    
    clear_rotation_keys();
}

void FHEController::clear_rotation_keys() {
    context->ClearEvalAutomorphismKeys();
}

void FHEController::clear_context(int bootstrapping_key_slots) {
    if (bootstrapping_key_slots != 0)
        clear_bootstrapping_and_rotation_keys(bootstrapping_key_slots);
    else
        clear_rotation_keys();

    context->ClearEvalMultKeys();
}

/*
 * CKKS Encoding/Decoding/Encryption/Decryption
 */
Ptxt FHEController::encode(const vector<double> &vec, int level, int plaintext_num_slots) {
    if (plaintext_num_slots == 0) {
        plaintext_num_slots = num_slots;
    }

    Ptxt p = context->MakeCKKSPackedPlaintext(vec, 1, level, nullptr, plaintext_num_slots);
    p->SetLength(plaintext_num_slots);
    return p;
}

Ptxt FHEController::encode(double val, int level, int plaintext_num_slots) {
    if (plaintext_num_slots == 0) {
        plaintext_num_slots = num_slots;
    }

    vector<double> vec;
    for (int i = 0; i < plaintext_num_slots; i++) {
        vec.push_back(val);
    }

    Ptxt p = context->MakeCKKSPackedPlaintext(vec, 1, level, nullptr, plaintext_num_slots);
    p->SetLength(plaintext_num_slots);
    return p;
}

Ctxt FHEController::encrypt(const vector<double> &vec, int level, int plaintext_num_slots) {
    if (plaintext_num_slots == 0) {
        plaintext_num_slots = num_slots;
    }

    Ptxt p = encode(vec, level, plaintext_num_slots);

    return context->Encrypt(p, key_pair.publicKey);
}

Ptxt FHEController::decrypt(const Ctxt &c) {
    Ptxt p;
    context->Decrypt(key_pair.secretKey, c, &p);
    return p;
}

vector<double> FHEController::decrypt_tovector(const Ctxt &c, int slots) {
    if (slots == 0) {
        slots = num_slots;
    }

    Ptxt p;
    context->Decrypt(key_pair.secretKey, c, &p);
    p->SetSlots(slots);
    p->SetLength(slots);
    vector<double> vec = p->GetRealPackedValue();
    return vec;
}

/*
 * Homomorphic operations
 */
Ctxt FHEController::add(const Ctxt &c1, const Ctxt &c2) {
    return context->EvalAdd(c1, c2);
}

Ctxt FHEController::mult(const Ctxt &c1, double d) {
    Ptxt p = encode(d, c1->GetLevel(), num_slots);
    return context->EvalMult(c1, p);
}

Ctxt FHEController::mult(const Ctxt &c, const Ptxt& p) {
    return context->EvalMult(c, p);
}

Ctxt FHEController::mult(const Ctxt &a, const Ctxt &b) {
    return context->EvalMult(a, b);
}

Ctxt FHEController::rotate(const Ctxt &c, int k) {
    return context->EvalRotate(c, k);
}

int g_er20_boots = 0;   // actual bootstraps that fired (gated skips not counted)
bool g_er20_single = false;   // ablation (env ER20_SINGLE_BTS): single-iteration bootstrapping instead of Meta-BTS

Ctxt FHEController::bootstrap(const Ctxt &c, bool timing) {
    // Deep-budget level gate: bootstrap only when the level has run down.
    if (circuit_depth >= 40 && static_cast<int>(c->GetLevel()) < circuit_depth - boot_reserve) {
        printf("[boot-SKIP] level=%d/%d\n", (int)c->GetLevel(), circuit_depth); fflush(stdout);
        return c;
    }
    auto start = start_time();
    // The deep budget uses 2-round Meta-BTS; the native budget uses a single iteration.
    Ctxt res = (circuit_depth >= 40 && !g_er20_single) ? context->EvalBootstrap(c, 2, 10) : context->EvalBootstrap(c);
    g_er20_boots++;
    print_duration(start, "[BOOT #" + to_string(g_er20_boots) + "] level " + to_string((int)c->GetLevel())
                   + "->" + to_string((int)res->GetLevel()) + " (" + to_string(c->GetSlots()) + " slots)");
    fflush(stdout);
    return res;
}

Ctxt FHEController::bootstrap(const Ctxt &c, int precision, bool timing) {
    if (circuit_depth >= 40 && static_cast<int>(c->GetLevel()) < circuit_depth - boot_reserve) {
        return c;   // deep-budget GetLevel gate
    }
    if (static_cast<int>(c->GetLevel()) + 2 < circuit_depth) {
        cout << "You are bootstrapping with remaining levels! You are at " << to_string(c->GetLevel()) << "/" << circuit_depth - 2 << endl;
    }

    auto start = start_time();

    Ctxt res = context->EvalBootstrap(c, 2, precision);

    if (timing) {
        print_duration(start, "Double Bootstrapping " + to_string(c->GetSlots()) + " slots");
    }


    return res;
}

Ctxt FHEController::relu(const Ctxt &c, double scale, bool timing) {
    auto start = start_time();


    Ctxt res = context->EvalChebyshevFunction([scale](double x) -> double { if (x < 0) return 0; else return (1 / scale) * x; }, c,
                                              -1,
                                              1, relu_degree);

    print_duration(start, "[relu d" + to_string(relu_degree) + "] level " + to_string((int)c->GetLevel())
                   + "->" + to_string((int)res->GetLevel()));
    fflush(stdout);
    return res;
}

/*
 * I/O
 */

void FHEController::print(const Ctxt &c, int slots, string prefix) {
    if (slots == 0) {
        slots = num_slots;
    }

    cout << prefix;

    Ptxt result;
    context->Decrypt(key_pair.secretKey, c, &result);
    result->SetSlots(num_slots);
    vector<double> v = result->GetRealPackedValue();

    cout << setprecision(3) << fixed;
    cout << "[ ";

    for (int i = 0; i < slots; i += 1) {
        string segno = "";
        if (v[i] > 0) {
            segno = " ";
        } else {
            segno = "-";
            v[i] = -v[i];
        }


        if (i == slots - 1) {
            cout << segno << v[i] << " ]";
        } else {
            if (abs(v[i]) < 0.00000001)
                cout << " 0.0000000000" << ", ";
            else
                cout << segno << v[i] << ", ";
        }
    }

    cout << endl;
}

/*
 * Convolutional Neural Network functions
 */
Ctxt FHEController::convbn_initial(const Ctxt &in, double scale, bool timing) {
    auto start = start_time();

    vector<Ctxt> c_rotations;

    int img_width = 32;
    int padding = 1;

    auto digits = context->EvalFastRotationPrecompute(in);

    c_rotations.push_back(
            context->EvalRotate(context->EvalFastRotation(in, -padding, context->GetCyclotomicOrder(), digits), -img_width ));
    c_rotations.push_back(context->EvalFastRotation(in, -img_width, context->GetCyclotomicOrder(), digits));
    c_rotations.push_back(
            context->EvalRotate(context->EvalFastRotation(in, padding, context->GetCyclotomicOrder(), digits), -img_width ));
    c_rotations.push_back(context->EvalFastRotation(in, -padding, context->GetCyclotomicOrder(), digits));
    c_rotations.push_back(in);
    c_rotations.push_back(context->EvalFastRotation(in, padding, context->GetCyclotomicOrder(), digits));
    c_rotations.push_back(
            context->EvalRotate(context->EvalFastRotation(in, -padding, context->GetCyclotomicOrder(), digits), img_width));
    c_rotations.push_back(context->EvalFastRotation(in, img_width, context->GetCyclotomicOrder(), digits));
    c_rotations.push_back(
            context->EvalRotate(context->EvalFastRotation(in, padding, context->GetCyclotomicOrder(), digits), img_width ));

    Ptxt bias = encode(read_values_from_file("../weights/conv1bn1-bias.bin", scale), in->GetLevel(), 16384);

    Ctxt finalsum;

    generate_rotation_keys({1024});

    for (int j = 0; j < 16; j++) {
        vector<Ctxt> k_rows;

        for (int k = 0; k < 9; k++) {
            vector<double> values = read_values_from_file("../weights/conv1bn1-ch" +
                                                          to_string(j) + "-k" + to_string(k+1) + ".bin", scale);
            Ptxt encoded = encode(values, in->GetLevel(), 16384);
            k_rows.push_back(context->EvalMult(c_rotations[k], encoded));
        }

        Ctxt sum = context->EvalAddMany(k_rows);

        Ctxt res = sum->Clone();

        res = add(res, context->EvalRotate(sum, 1024));
        res = add(res, context->EvalRotate(context->EvalRotate(sum, 1024), 1024));
        res = mult(res, mask_from_to(0, 1024, res->GetLevel()));


        if (j == 0) {
            finalsum = res->Clone();
            finalsum = context->EvalRotate(finalsum, 1024);
        } else {
            finalsum = context->EvalAdd(finalsum, res);
            finalsum = context->EvalRotate(finalsum, 1024);
        }

    }

    finalsum = context->EvalAdd(finalsum, bias);

    if (timing) {
        print_duration(start, "Initial layer");
    }


    return finalsum;
}

Ctxt FHEController::convbn(const Ctxt &in, int layer, int n, double scale, bool timing) {
    if (er20_width > 0) return convbn_par(in, layer, n, 32, 16, 1024, 16384, scale, er20_width, timing);
    auto start = start_time();

    vector<Ctxt> c_rotations;

    int img_width = 32;
    int padding = 1;

    auto digits = context->EvalFastRotationPrecompute(in);


    c_rotations.push_back(
            context->EvalRotate(context->EvalFastRotation(in, -padding, context->GetCyclotomicOrder(), digits), -img_width ));
    c_rotations.push_back(context->EvalFastRotation(in, -img_width, context->GetCyclotomicOrder(), digits));
    c_rotations.push_back(
            context->EvalRotate(context->EvalFastRotation(in, padding, context->GetCyclotomicOrder(), digits), -img_width ));
    c_rotations.push_back(context->EvalFastRotation(in, -padding, context->GetCyclotomicOrder(), digits));
    c_rotations.push_back(in);
    c_rotations.push_back(context->EvalFastRotation(in, padding, context->GetCyclotomicOrder(), digits));
    c_rotations.push_back(
            context->EvalRotate(context->EvalFastRotation(in, -padding, context->GetCyclotomicOrder(), digits), img_width));
    c_rotations.push_back(context->EvalFastRotation(in, img_width, context->GetCyclotomicOrder(), digits));
    c_rotations.push_back(
            context->EvalRotate(context->EvalFastRotation(in, padding, context->GetCyclotomicOrder(), digits), img_width ));

    Ptxt bias = encode(read_values_from_file("../weights/layer" + to_string(layer) + "-conv" + to_string(n) + "bn" + to_string(n) + "-bias.bin", scale), in->GetLevel(), 16384);

    Ctxt finalsum;

    for (int j = 0; j < 16; j++) {
        vector<Ctxt> k_rows;

        for (int k = 0; k < 9; k++) {
            vector<double> values = read_values_from_file("../weights/layer" + to_string(layer) + "-conv" + to_string(n) + "bn" + to_string(n) + "-ch" +
                                                      to_string(j) + "-k" + to_string(k+1) + ".bin", scale);
            Ptxt encoded = encode(values, in->GetLevel(), 16384);
            k_rows.push_back(context->EvalMult(c_rotations[k], encoded));
        }

        Ctxt sum = context->EvalAddMany(k_rows);
        if (j == 0) {
            finalsum = sum->Clone();
            finalsum = context->EvalRotate(finalsum, -1024);
        } else {
            finalsum = context->EvalAdd(finalsum, sum);
            finalsum = context->EvalRotate(finalsum, -1024);
        }

    }

    finalsum = context->EvalAdd(finalsum, bias);

    if (timing) {
        print_duration(start, "Block " + to_string(layer) + " - convbn" + to_string(n));
    }

    return finalsum;
}

Ctxt FHEController::convbn2(const Ctxt &in, int layer, int n, double scale, bool timing) {
    if (er20_width > 0) return convbn_par(in, layer, n, 16, 32, 256, 8192, scale, er20_width, timing);
    auto start = start_time();

    vector<Ctxt> c_rotations;

    int img_width = 16;
    int padding = 1;

    auto digits = context->EvalFastRotationPrecompute(in);


    c_rotations.push_back(
            context->EvalRotate(context->EvalFastRotation(in, -padding, context->GetCyclotomicOrder(), digits), -img_width ));
    c_rotations.push_back(context->EvalFastRotation(in, -img_width, context->GetCyclotomicOrder(), digits));
    c_rotations.push_back(
            context->EvalRotate(context->EvalFastRotation(in, padding, context->GetCyclotomicOrder(), digits), -img_width ));
    c_rotations.push_back(context->EvalFastRotation(in, -padding, context->GetCyclotomicOrder(), digits));
    c_rotations.push_back(in);
    c_rotations.push_back(context->EvalFastRotation(in, padding, context->GetCyclotomicOrder(), digits));
    c_rotations.push_back(
            context->EvalRotate(context->EvalFastRotation(in, -padding, context->GetCyclotomicOrder(), digits), img_width));
    c_rotations.push_back(context->EvalFastRotation(in, img_width, context->GetCyclotomicOrder(), digits));
    c_rotations.push_back(
            context->EvalRotate(context->EvalFastRotation(in, padding, context->GetCyclotomicOrder(), digits), img_width ));

    Ptxt bias = encode(read_values_from_file("../weights/layer" + to_string(layer) + "-conv" + to_string(n) + "bn" + to_string(n) + "-bias.bin", scale), circuit_depth-2, 8192);

    Ctxt finalsum;

    for (int j = 0; j < 32; j++) {
        vector<Ctxt> k_rows;

        for (int k = 0; k < 9; k++) {
            vector<double> values = read_values_from_file("../weights/layer" + to_string(layer) + "-conv" + to_string(n) + "bn" + to_string(n) + "-ch" +
                                                          to_string(j) + "-k" + to_string(k+1) + ".bin", scale);
            Ptxt encoded = encode(values, circuit_depth - 2, 8192);
            k_rows.push_back(context->EvalMult(c_rotations[k], encoded));
        }

        Ctxt sum = context->EvalAddMany(k_rows);
        if (j == 0) {
            finalsum = sum->Clone();
            finalsum = context->EvalRotate(finalsum, -256);
        } else {
            finalsum = context->EvalAdd(finalsum, sum);
            finalsum = context->EvalRotate(finalsum, -256);
        }

    }

    finalsum = context->EvalAdd(finalsum, bias);

    if (timing) {
        print_duration(start, "Block " + to_string(layer) + " - convbn" + to_string(n));
    }

    return finalsum;
}

Ctxt FHEController::convbn3(const Ctxt &in, int layer, int n, double scale, bool timing) {
    if (er20_width > 0) return convbn_par(in, layer, n, 8, 64, 64, 4096, scale, er20_width, timing);
    auto start = start_time();

    vector<Ctxt> c_rotations;

    int img_width = 8;
    int padding = 1;

    auto digits = context->EvalFastRotationPrecompute(in);


    c_rotations.push_back(
            context->EvalRotate(context->EvalFastRotation(in, -padding, context->GetCyclotomicOrder(), digits), -img_width ));
    c_rotations.push_back(context->EvalFastRotation(in, -img_width, context->GetCyclotomicOrder(), digits));
    c_rotations.push_back(
            context->EvalRotate(context->EvalFastRotation(in, padding, context->GetCyclotomicOrder(), digits), -img_width ));
    c_rotations.push_back(context->EvalFastRotation(in, -padding, context->GetCyclotomicOrder(), digits));
    c_rotations.push_back(in);
    c_rotations.push_back(context->EvalFastRotation(in, padding, context->GetCyclotomicOrder(), digits));
    c_rotations.push_back(
            context->EvalRotate(context->EvalFastRotation(in, -padding, context->GetCyclotomicOrder(), digits), img_width));
    c_rotations.push_back(context->EvalFastRotation(in, img_width, context->GetCyclotomicOrder(), digits));
    c_rotations.push_back(
            context->EvalRotate(context->EvalFastRotation(in, padding, context->GetCyclotomicOrder(), digits), img_width ));

    Ptxt bias = encode(read_values_from_file("../weights/layer" + to_string(layer) + "-conv" + to_string(n) + "bn" + to_string(n) + "-bias.bin", scale), c_rotations[0]->GetLevel(), 4096);

    Ctxt finalsum;

    for (int j = 0; j < 64; j++) {
        vector<Ctxt> k_rows;

        for (int k = 0; k < 9; k++) {
            vector<double> values = read_values_from_file("../weights/layer" + to_string(layer) + "-conv" + to_string(n) + "bn" + to_string(n) + "-ch" +
                                                          to_string(j) + "-k" + to_string(k+1) + ".bin", scale);
            Ptxt encoded = encode(values, c_rotations[0]->GetLevel(), 4096);
            k_rows.push_back(context->EvalMult(c_rotations[k], encoded));
        }

        Ctxt sum = context->EvalAddMany(k_rows);
        if (j == 0) {
            finalsum = sum->Clone();
            finalsum = context->EvalRotate(finalsum, -64);
        } else {
            finalsum = context->EvalAdd(finalsum, sum);
            finalsum = context->EvalRotate(finalsum, -64);
        }

    }

    finalsum = context->EvalAdd(finalsum, bias);

    if (timing) {
        print_duration(start, "Block" + to_string(layer) + " - convbn" + to_string(n));
    }

    return finalsum;
}

// ER20 parallel conv: 8 independent hoisted kernel rotations + parallel channel reduction.
// Same math as convbn/convbn2/convbn3 (validated bit-identical), but one parallel round per stage.
// Reads the BN-folded weights. Needs keys: {+-1,+-(w-1),+-w,+-(w+1)} and {-stride*k, k=1..Cout-1}.
Ctxt FHEController::convbn_par(const Ctxt &in, int layer, int n, int img_width, int Cout, int stride,
                              int nslots, double scale, int width, bool timing) {
    auto start = start_time();
    uint32_t cyc = context->GetCyclotomicOrder();
    auto digits = context->EvalFastRotationPrecompute(in);

    // (1) 8 independent hoisted kernel rotations by the full 3x3 offsets (center = in).
    int off[9] = {-img_width - 1, -img_width, -img_width + 1, -1, 0, +1, img_width - 1, img_width, img_width + 1};
    vector<Ctxt> r(9);
    r[4] = in;
    #pragma omp parallel for num_threads(width) schedule(dynamic) if (width > 1)
    for (int t = 0; t < 8; t++) {
        int tap = (t < 4) ? t : t + 1;
        r[tap] = context->EvalFastRotation(in, off[tap], cyc, digits);
    }

    // pre-encode the BN-folded weights serially (file I/O + encode not thread-safe)
    string stem = "../weights/layer" + to_string(layer) + "-conv" + to_string(n) + "bn" + to_string(n);
    Ptxt bias = encode(read_values_from_file(stem + "-bias.bin", scale), in->GetLevel(), nslots);
    vector<vector<Ptxt>> wp(Cout, vector<Ptxt>(9));
    for (int j = 0; j < Cout; j++)
        for (int k = 0; k < 9; k++)
            wp[j][k] = encode(read_values_from_file(stem + "-ch" + to_string(j) + "-k" + to_string(k + 1) + ".bin", scale),
                              in->GetLevel(), nslots);

    // (parallel) per-channel weighted tap sums
    vector<Ctxt> chsum(Cout);
    #pragma omp parallel for num_threads(width) schedule(dynamic) if (width > 1)
    for (int j = 0; j < Cout; j++) {
        vector<Ctxt> krows(9);
        for (int k = 0; k < 9; k++) krows[k] = context->EvalMult(r[k], wp[j][k]);
        chsum[j] = context->EvalAddMany(krows);
    }

    // (2) parallel channel reduction: rot each chsum[j] to its place, then AddMany.
    vector<Ctxt> shifted(Cout);
    #pragma omp parallel for num_threads(width) schedule(dynamic) if (width > 1)
    for (int j = 0; j < Cout; j++) {
        int amt = -stride * (Cout - j);
        shifted[j] = (amt % nslots == 0) ? chsum[j]->Clone() : context->EvalRotate(chsum[j], amt);
    }
    Ctxt finalsum = context->EvalAddMany(shifted);
    finalsum = context->EvalAdd(finalsum, bias);

    print_duration(start, "[conv L" + to_string(layer) + "n" + to_string(n) + " ER20] level "
                   + to_string((int)in->GetLevel()) + "->" + to_string((int)finalsum->GetLevel()));
    fflush(stdout);
    return finalsum;
}

// ===================== s128 generalized building blocks =====================
// Every layout below was validated in numpy against PyTorch before use.

Ctxt FHEController::convbn_par_named(const Ctxt &in, const string &stem_name, int img_width, int Cout,
                                     int block, int nslots, double scale, int width, bool timing) {
    auto start = start_time();
    uint32_t cyc = context->GetCyclotomicOrder();
    auto digits = context->EvalFastRotationPrecompute(in);

    int off[9] = {-img_width - 1, -img_width, -img_width + 1,
                  -1,              0,          +1,
                   img_width - 1,  img_width,  img_width + 1};
    vector<Ctxt> r(9);
    r[4] = in;
    #pragma omp parallel for num_threads(width) schedule(dynamic) if (width > 1)
    for (int t = 0; t < 8; t++) {
        int tap = (t < 4) ? t : t + 1;
        r[tap] = context->EvalFastRotation(in, off[tap], cyc, digits);
    }

    string stem = weights_dir + stem_name;
    Ptxt bias = encode(read_values_from_file(stem + "-bias.bin", scale), in->GetLevel(), nslots);
    vector<vector<Ptxt>> wp(Cout, vector<Ptxt>(9));
    for (int j = 0; j < Cout; j++)
        for (int k = 0; k < 9; k++)
            wp[j][k] = encode(read_values_from_file(stem + "-ch" + to_string(j) + "-k" + to_string(k + 1) + ".bin", scale),
                              in->GetLevel(), nslots);

    vector<Ctxt> chsum(Cout);
    #pragma omp parallel for num_threads(width) schedule(dynamic) if (width > 1)
    for (int j = 0; j < Cout; j++) {
        vector<Ctxt> krows(9);
        for (int k = 0; k < 9; k++) krows[k] = context->EvalMult(r[k], wp[j][k]);
        chsum[j] = context->EvalAddMany(krows);
    }

    vector<Ctxt> shifted(Cout);
    #pragma omp parallel for num_threads(width) schedule(dynamic) if (width > 1)
    for (int j = 0; j < Cout; j++) {
        int amt = -block * (Cout - j);
        shifted[j] = (amt % nslots == 0) ? chsum[j]->Clone() : context->EvalRotate(chsum[j], amt);
    }
    Ctxt finalsum = context->EvalAddMany(shifted);
    finalsum = context->EvalAdd(finalsum, bias);

    print_duration(start, "[conv " + stem_name + "] level " + to_string((int)in->GetLevel())
                   + "->" + to_string((int)finalsum->GetLevel()));
    fflush(stdout);
    return finalsum;
}

vector<Ctxt> FHEController::convbn_par_down(const Ctxt &in, const string &stem_name, int img_width,
                                            int Cin, int block, int nslots, double scale, int width,
                                            bool is1x1, bool timing) {
    auto start = start_time();
    uint32_t cyc = context->GetCyclotomicOrder();

    vector<Ctxt> r(9);
    if (is1x1) {
        r[0] = in;                                        // centre tap only
    } else {
        auto digits = context->EvalFastRotationPrecompute(in);
        int off[9] = {-img_width - 1, -img_width, -img_width + 1,
                      -1,              0,          +1,
                       img_width - 1,  img_width,  img_width + 1};
        r[4] = in;
        #pragma omp parallel for num_threads(width) schedule(dynamic) if (width > 1)
        for (int t = 0; t < 8; t++) {
            int tap = (t < 4) ? t : t + 1;
            r[tap] = context->EvalFastRotation(in, off[tap], cyc, digits);
        }
    }

    string stem = weights_dir + stem_name;
    int ntap = is1x1 ? 1 : 9;
    vector<Ctxt> out;
    for (int g = 0; g < 2; g++) {
        Ptxt bias = encode(read_values_from_file(stem + "-bias" + to_string(g + 1) + ".bin", scale),
                           in->GetLevel(), nslots);
        vector<vector<Ptxt>> wp(Cin, vector<Ptxt>(ntap));
        for (int jj = 0; jj < Cin; jj++)
            for (int k = 0; k < ntap; k++)
                wp[jj][k] = encode(read_values_from_file(stem + "-ch" + to_string(g * Cin + jj)
                                                         + "-k" + to_string(k + 1) + ".bin", scale),
                                   in->GetLevel(), nslots);

        vector<Ctxt> shifted(Cin);
        #pragma omp parallel for num_threads(width) schedule(dynamic) if (width > 1)
        for (int jj = 0; jj < Cin; jj++) {
            vector<Ctxt> krows(ntap);
            for (int k = 0; k < ntap; k++) krows[k] = context->EvalMult(r[k], wp[jj][k]);
            Ctxt s = context->EvalAddMany(krows);
            int amt = -block * (Cin - jj);
            shifted[jj] = (amt % nslots == 0) ? s->Clone() : context->EvalRotate(s, amt);
        }
        Ctxt fs = context->EvalAddMany(shifted);
        out.push_back(context->EvalAdd(fs, bias));
    }

    print_duration(start, "[down " + stem_name + "] level " + to_string((int)in->GetLevel())
                   + "->" + to_string((int)out[0]->GetLevel()));
    fflush(stdout);
    return out;
}

Ctxt FHEController::compact_pack(const Ctxt &cin, int C, int H, int W, int nslots, bool timing) {
    auto start = start_time();
    const int blk = H * W;
    const int outblk = (H / 2) * (W / 2);
    const int n = W / 2;
    int steps = 0;
    while ((1 << (steps + 1)) <= n) steps++;              // steps = log2(W/2)

    Ctxt v = cin->Clone();
    int lvl = v->GetLevel();

    // phase 1 - gather the even columns of every row into the first W/2 slots of that row
    for (int t = 0; t < steps; t++) {
        v = context->EvalAdd(v, context->EvalRotate(v, 1 << t));
        if (t < steps - 1) {
            int m = 1 << (t + 1);
            vector<double> mask(nslots);
            for (int i = 0; i < nslots; i++) mask[i] = ((i % (2 * m)) < m) ? 1.0 : 0.0;
            v = context->EvalMult(v, encode(mask, v->GetLevel(), nslots));
        }
    }

    // phase 2 - gather the even rows, compacting them into the first outblk slots of each block
    Ctxt acc;
    for (int i = 0; i < H / 2; i++) {
        vector<double> mask(nslots, 0.0);
        for (int b = 0; b < C; b++)
            for (int t = 0; t < n; t++) {
                int idx = b * blk + i * n + t;
                if (idx < nslots) mask[idx] = 1.0;
            }
        Ctxt term = context->EvalMult(v, encode(mask, v->GetLevel(), nslots));
        acc = (i == 0) ? term : context->EvalAdd(acc, term);
        if (i < H / 2 - 1) v = context->EvalRotate(v, 2 * W - n);
    }

    // phase 3 - pack the C channel blocks contiguously at the new block size
    Ctxt out;
    for (int i = 0; i < C; i++) {
        vector<double> mask(nslots, 0.0);
        for (int t = 0; t < outblk; t++) {
            int idx = i * blk + t;
            if (idx < nslots) mask[idx] = 1.0;
        }
        Ctxt term = context->EvalMult(acc, encode(mask, acc->GetLevel(), nslots));
        out = (i == 0) ? term : context->EvalAdd(out, term);
        out = context->EvalRotate(out, -(blk - outblk));
    }
    out = context->EvalRotate(out, (blk - outblk) * C);

    // The result occupies the first C*outblk slots; everything above is residue, and the ciphertext is
    // still viewed at nslots. Masking the residue and making the data periodic is left to merge_two,
    // which does it once for the merged pair instead of once per half.

    print_duration(start, "[compact " + to_string(C) + "ch " + to_string(H) + "->" + to_string(H / 2)
                   + "] level " + to_string(lvl) + "->" + to_string((int)out->GetLevel()));
    fflush(stdout);
    return out;
}

// Concatenate two compact_pack outputs into one 2n-slot ciphertext (a | b).
// a and b hold their data in the first n slots with residue above, both viewed at nslots (2n <= nslots).
// One mask clears the residue of both, b moves into a's empty upper range, and the pair is replicated
// around the ring. Reducing the slot count with SetSlots is only valid if the plaintext is PERIODIC in
// the new count, which the replication guarantees. Cost: 1 level and 1 + log2(nslots / 2n) rotations,
// against 2 levels and 2 * log2(nslots / n) rotations when each half was masked and replicated alone.
Ctxt FHEController::merge_two(const Ctxt &a, const Ctxt &b, int n, int nslots) {
    vector<double> keep(nslots, 0.0);
    for (int i = 0; i < n && i < nslots; i++) keep[i] = 1.0;

    Ctxt A = context->EvalMult(a, encode(keep, a->GetLevel(), nslots));
    Ctxt B = context->EvalMult(b, encode(keep, b->GetLevel(), nslots));
    Ctxt out = context->EvalAdd(A, context->EvalRotate(B, -n));        // a | b | 0 | ...

    for (int r = 2 * n; r < nslots; r <<= 1) {
        out = context->EvalAdd(out, context->EvalRotate(out, -r));     // a | b | a | b | ...
    }
    out->SetSlots(2 * n);
    return out;
}

// Downsampling repack. a and b are the two halves of the convolution output: Cin channels of HxW,
// nonzero only at even (r, c), each holding half = Cin*H*W slots. The result is 2*Cin channels of
// (H/2)x(W/2), viewed at 2*Cin*(H/2)*(W/2) slots. The order follows the slot occupancy of a half:
//   2*half >  full : the merged pair would not fit in the ring, so compact each half, then merge.
//   2*half <= full : merge the halves into one ciphertext and compact once (the baseline order),
//                    which runs the column and row gathers once instead of once per half.
// For the 128x128 network the first downsampling block (16 ch at 64x64, half = 65536) takes the
// first branch and the second (32 ch at 32x32, half = 32768) the second.
Ctxt FHEController::down_repack(const Ctxt &a, const Ctxt &b, int Cin, int H, int W, int full) {
    const int half = Cin * H * W;
    const int outblk = (H / 2) * (W / 2);
    if (2 * half > full) {
        return merge_two(compact_pack(a, Cin, H, W, full),
                         compact_pack(b, Cin, H, W, full),
                         Cin * outblk, full);
    }

    // Merge: each half is periodic in `half`, so viewing it at m = 2*half shows two copies. Keep a's
    // lower copy and b's upper copy; no rotation.
    const int m = 2 * half;
    Ctxt A = a->Clone();
    Ctxt B = b->Clone();
    A->SetSlots(m);
    B->SetSlots(m);
    vector<double> lo(m, 0.0), hi(m, 0.0);
    for (int i = 0; i < half; i++) {
        lo[i] = 1.0;
        hi[half + i] = 1.0;
    }
    Ctxt merged = context->EvalAdd(context->EvalMult(A, encode(lo, A->GetLevel(), m)),
                                   context->EvalMult(B, encode(hi, B->GetLevel(), m)));

    // Compact once as 2*Cin channels, then clear the residue and make the result periodic in its own
    // slot count so it can be viewed there.
    const int n = 2 * Cin * outblk;
    Ctxt out = compact_pack(merged, 2 * Cin, H, W, m);
    vector<double> keep(m, 0.0);
    for (int i = 0; i < n; i++) keep[i] = 1.0;
    out = context->EvalMult(out, encode(keep, out->GetLevel(), m));
    for (int r = n; r < m; r <<= 1) {
        out = context->EvalAdd(out, context->EvalRotate(out, -r));
    }
    out->SetSlots(n);
    return out;
}

// Rotation indices required by down_repack for one downsampling block (same occupancy rule).
vector<int> FHEController::down_rotations(int Cin, int H, int W, int full) {
    return (2 * Cin * H * W > full) ? compact_rotations(Cin, H, W) : compact_rotations(2 * Cin, H, W);
}

Ctxt FHEController::expand_pack(const Ctxt &cin, int C, int H, int W, int nslots, bool timing) {
    auto start = start_time();
    const int blk = H * W;
    const int outblk = (H / 2) * (W / 2);
    const int n = W / 2;
    int steps = 0;
    while ((1 << (steps + 1)) <= n) steps++;              // steps = log2(W/2)

    Ctxt v = cin->Clone();
    if (static_cast<int>(v->GetSlots()) < nslots) v->SetSlots(nslots);   // upward: periodic, free
    int lvl = v->GetLevel();

    // phase 1 - channel unpack: block i (outblk slots at i*outblk) moves to i*blk. Masking every block
    // first and then sliding the accumulator one block step per channel reuses a single rotation key.
    vector<Ctxt> picked(C);
    for (int i = 0; i < C; i++) {
        vector<double> mask(nslots, 0.0);
        for (int t = 0; t < outblk; t++) mask[i * outblk + t] = 1.0;
        picked[i] = context->EvalMult(v, encode(mask, v->GetLevel(), nslots));
    }
    Ctxt acc = picked[C - 1];
    for (int i = C - 2; i >= 0; i--) {
        acc = context->EvalAdd(context->EvalRotate(acc, -(blk - outblk)), picked[i]);
    }

    // phase 2 - row spread: row i of every block (n slots at i*n) moves to row 2i (2i*W)
    v = acc;
    vector<Ctxt> rows(H / 2);
    for (int i = 0; i < H / 2; i++) {
        vector<double> mask(nslots, 0.0);
        for (int b = 0; b < C; b++)
            for (int t = 0; t < n; t++) mask[b * blk + i * n + t] = 1.0;
        rows[i] = context->EvalMult(v, encode(mask, v->GetLevel(), nslots));
    }
    acc = rows[H / 2 - 1];
    for (int i = H / 2 - 2; i >= 0; i--) {
        acc = context->EvalAdd(context->EvalRotate(acc, -(2 * W - n)), rows[i]);
    }

    // phase 3 - column spread: column j moves to 2j. Bits are processed from the highest: at step t a
    // value whose current column has bit t set moves right by 2^t, so after all steps it has moved by j.
    v = acc;
    for (int t = steps - 1; t >= 0; t--) {
        vector<double> mv(nslots, 0.0), keep(nslots, 0.0);
        for (int i = 0; i < nslots; i++) {
            bool m = ((i % W) >> t) & 1;
            mv[i] = m ? 1.0 : 0.0;
            keep[i] = m ? 0.0 : 1.0;
        }
        Ctxt moved = context->EvalMult(v, encode(mv, v->GetLevel(), nslots));
        Ctxt kept = context->EvalMult(v, encode(keep, v->GetLevel(), nslots));
        v = context->EvalAdd(kept, context->EvalRotate(moved, -(1 << t)));
    }

    print_duration(start, "[expand " + to_string(C) + "ch " + to_string(H / 2) + "->" + to_string(H)
                   + "] level " + to_string(lvl) + "->" + to_string((int)v->GetLevel()));
    fflush(stdout);
    return v;
}

vector<int> FHEController::expand_rotations(int C, int H, int W) {
    const int blk = H * W, outblk = (H / 2) * (W / 2), n = W / 2;
    vector<int> idx = {-(blk - outblk), -(2 * W - n)};
    for (int t = 1; t < n; t <<= 1) idx.push_back(-t);
    return idx;
}

Ctxt FHEController::relu_derivative(const Ctxt &c, bool timing) {
    auto start = start_time();
    // Coefficients of the forward ReLU polynomial (EvalChebyshevFunction builds the same ones), in
    // OpenFHE's convention f = a_0/2 + sum_k a_k T_k. Term-by-term derivative in that convention:
    // d_{j-1} = d_{j+1} + 2 j a_j for j = degree .. 1.
    const int deg = relu_degree;
    vector<double> a = EvalChebyshevCoefficients([](double x) -> double { return x < 0 ? 0.0 : x; },
                                                 -1, 1, deg);
    vector<double> d(deg + 2, 0.0);
    for (int j = deg; j >= 1; j--) d[j - 1] = d[j + 1] + 2.0 * j * a[j];
    d.resize(deg);
    Ctxt res = context->EvalChebyshevSeries(c, d, -1, 1);
    print_duration(start, "[relu' d" + to_string(deg - 1) + "] level " + to_string((int)c->GetLevel())
                   + "->" + to_string((int)res->GetLevel()));
    fflush(stdout);
    return res;
}

double FHEController::relu_at_zero() {
    // p(0) of the ReLU polynomial evaluated by relu(.., 1.0): a_0/2 + sum_k a_k T_k(0), with T_k(0) = 0
    // for odd k and (-1)^(k/2) for even k
    vector<double> a = EvalChebyshevCoefficients([](double x) -> double { return x < 0 ? 0.0 : x; },
                                                 -1, 1, relu_degree);
    double p0 = a[0] / 2;
    for (int k = 2; k < (int)a.size(); k += 2) p0 += ((k / 2) % 2 ? -1.0 : 1.0) * a[k];
    return p0;
}

Ctxt FHEController::relu_centered(const Ctxt &c, bool timing) {
    // The interpolant is not 0 at 0 (p(0) ~ 4e-3 at degree 119). For the gradient ReLU of Layer-CAM,
    // whose inputs sit near 0 for most requests, that offset divided by the per-channel scale adds a
    // gradient-independent copy of the activations to the map; subtracting it costs no level.
    return context->EvalSub(relu(c, 1.0, timing), relu_at_zero());
}

vector<int> FHEController::compact_rotations(int C, int H, int W) {
    vector<int> idx;
    const int blk = H * W, outblk = (H / 2) * (W / 2), n = W / 2;
    int steps = 0;
    while ((1 << (steps + 1)) <= n) steps++;
    for (int t = 0; t < steps; t++) idx.push_back(1 << t);       // phase 1
    idx.push_back(2 * W - n);                                    // phase 2
    idx.push_back(-(blk - outblk));                              // phase 3
    idx.push_back((blk - outblk) * C);
    for (int r = C * outblk; r < 65536; r <<= 1) idx.push_back(-r);   // merge_two: placement + replication
    return idx;
}

vector<vector<double>> FHEController::gradcam(const Ctxt& lastconv, int num_classes, int num_channels, int spatial) {
    // Last-layer Grad-CAM == CAM: because the head is global-avg-pool + linear FC, the class weight
    // alpha_k^c reduces to the (plaintext) FC weight w^c_k. So no gradients: heatmap_c = Σ_k w^c_k · A^k.
    num_slots = num_channels * spatial;
    // fc.bin layout (Utils.h read_fc_weight / resnet20_export): fc[k*num_classes + c] = w^c_k
    vector<double> fc = read_values_from_file("../weights/fc.bin");
    vector<vector<double>> maps;
    for (int c = 0; c < num_classes; c++) {
        // per-channel class weight, broadcast across each channel's `spatial` block
        vector<double> Wc((size_t)num_slots, 0.0);
        for (int k = 0; k < num_channels; k++)
            for (int s = 0; s < spatial; s++)
                Wc[(size_t)k * spatial + s] = fc[(size_t)k * num_classes + c];
        Ptxt wp = encode(Wc, lastconv->GetLevel(), num_slots);
        Ctxt masked = mult(lastconv, wp);                      // block k = w^c_k · A^k   (one mult level)
        // channel reduction: sum the num_channels blocks into block 0 (log-steps, rotations only)
        Ctxt acc = masked;
        for (int r = spatial; r < num_slots; r <<= 1)
            acc = add(acc, context->EvalRotate(acc, r));
        maps.push_back(decrypt_tovector(acc, spatial));        // block 0 = the `spatial` heatmap
    }
    return maps;
}

vector<Ctxt> FHEController::convbn1632sx(const Ctxt &in, int layer, int n, double scale, bool timing) {
    auto start = start_time();

    vector<Ctxt> c_rotations;

    int img_width = 32;
    int padding = 1;

    auto digits = context->EvalFastRotationPrecompute(in);

    c_rotations.push_back(
            context->EvalRotate(context->EvalFastRotation(in, -(img_width), context->GetCyclotomicOrder(), digits), -padding));
    c_rotations.push_back(context->EvalFastRotation(in, -img_width, context->GetCyclotomicOrder(), digits));
    c_rotations.push_back(
            context->EvalRotate(context->EvalFastRotation(in, -(img_width), context->GetCyclotomicOrder(), digits), padding));
    c_rotations.push_back(context->EvalFastRotation(in, -padding, context->GetCyclotomicOrder(), digits));
    c_rotations.push_back(in);
    c_rotations.push_back(context->EvalFastRotation(in, padding, context->GetCyclotomicOrder(), digits));
    c_rotations.push_back(
            context->EvalRotate(context->EvalFastRotation(in, (img_width), context->GetCyclotomicOrder(), digits), -padding));
    c_rotations.push_back(context->EvalFastRotation(in, img_width, context->GetCyclotomicOrder(), digits));
    c_rotations.push_back(
            context->EvalRotate(context->EvalFastRotation(in, (img_width), context->GetCyclotomicOrder(), digits), padding));

    vector<Ctxt> applied_filters16;
    vector<Ctxt> applied_filters32;


    Ptxt bias1 = encode(read_values_from_file("../weights/layer" + to_string(layer) + "-conv" + to_string(n) + "bn" + to_string(n) + "-bias1.bin", scale), in->GetLevel(), 16384);
    Ptxt bias2 = encode(read_values_from_file("../weights/layer" + to_string(layer) + "-conv" + to_string(n) + "bn" + to_string(n) + "-bias2.bin", scale), in->GetLevel(), 16384);

    Ctxt finalSum016;
    Ctxt finalSum1632;

    for (int j = 0; j < 16; j++) {
        vector<Ctxt> k_rows016;
        vector<Ctxt> k_rows1632;

        for (int k = 0; k < 9; k++) {
            vector<double> values = read_values_from_file("../weights/layer" + to_string(layer) + "-conv" + to_string(n) + "bn" + to_string(n) + "-ch" +
                                                      to_string(j) + "-k" + to_string(k+1) + ".bin", scale);
            k_rows016.push_back(context->EvalMult(c_rotations[k], encode(values, in->GetLevel(), 16384)));

            values = read_values_from_file("../weights/layer" + to_string(layer) + "-conv" + to_string(n) + "bn" + to_string(n) + "-ch" +
                                       to_string(j+16) + "-k" + to_string(k+1) + ".bin", scale);
            k_rows1632.push_back(context->EvalMult(c_rotations[k], encode(values, in->GetLevel(), 16384)));
        }

        Ctxt sum016 = context->EvalAddMany(k_rows016);
        Ctxt sum1632 = context->EvalAddMany(k_rows1632);

        if (j == 0) {
            finalSum016 = sum016->Clone();
            finalSum016 = context->EvalRotate(finalSum016, -1024);
            finalSum1632 = sum1632->Clone();
            finalSum1632 = context->EvalRotate(finalSum1632, -1024);
        } else {
            finalSum016 = context->EvalAdd(finalSum016, sum016);
            finalSum016 = context->EvalRotate(finalSum016, -1024);
            finalSum1632 = context->EvalAdd(finalSum1632, sum1632);
            finalSum1632 = context->EvalRotate(finalSum1632, -1024);
        }

    }

    finalSum016 = context->EvalAdd(finalSum016, bias1);
    finalSum1632 = context->EvalAdd(finalSum1632, bias2);

    if (timing) {
        print_duration(start, "Block " + to_string(layer) + " - convbnSx" + to_string(n));
    }

    return {finalSum016, finalSum1632};
}

vector<Ctxt> FHEController::convbn1632dx(const Ctxt &in, int layer, int n, double scale, bool timing) {
    auto start = start_time();

    vector<Ctxt> applied_filters16;
    vector<Ctxt> applied_filters32;

    Ptxt bias1 = encode(read_values_from_file("../weights/layer" + to_string(layer) + "dx-conv" + to_string(n) + "bn" + to_string(n) + "-bias1.bin", scale), in->GetLevel(), 16384);
    Ptxt bias2 = encode(read_values_from_file("../weights/layer" + to_string(layer) + "dx-conv" + to_string(n) + "bn" + to_string(n) + "-bias2.bin", scale), in->GetLevel(), 16384);

    Ctxt finalSum016;
    Ctxt finalSum1632;

    for (int j = 0; j < 16; j++) {
        vector<Ctxt> k_rows016;
        vector<Ctxt> k_rows1632;

        vector<double> values = read_values_from_file("../weights/layer" + to_string(layer) + "dx-conv" + to_string(n) + "bn" + to_string(n) + "-ch" +
                                                      to_string(j) + "-k" + to_string(1) + ".bin", scale);
        k_rows016.push_back(context->EvalMult(in, encode(values, in->GetLevel(), num_slots)));

        values = read_values_from_file("../weights/layer" + to_string(layer) + "dx-conv" + to_string(n) + "bn" + to_string(n) + "-ch" +
                                       to_string(j+16) + "-k" + to_string(1) + ".bin", scale);

        k_rows1632.push_back(context->EvalMult(in, encode(values, in->GetLevel(), num_slots)));

        Ctxt sum016 = context->EvalAddMany(k_rows016);
        Ctxt sum1632 = context->EvalAddMany(k_rows1632);

        if (j == 0) {
            finalSum016 = sum016->Clone();
            finalSum016 = context->EvalRotate(finalSum016, -1024);
            finalSum1632 = sum1632->Clone();
            finalSum1632 = context->EvalRotate(finalSum1632, -1024);
        } else {
            finalSum016 = context->EvalAdd(finalSum016, sum016);
            finalSum016 = context->EvalRotate(finalSum016, -1024);
            finalSum1632 = context->EvalAdd(finalSum1632, sum1632);
            finalSum1632 = context->EvalRotate(finalSum1632, -1024);
        }

    }

    finalSum016 = context->EvalAdd(finalSum016, bias1);
    finalSum1632 = context->EvalAdd(finalSum1632, bias2);

    if (timing) {
        print_duration(start, "Block " + to_string(layer) + " - convbnDx" + to_string(n));
    }

    return {finalSum016, finalSum1632};
}

vector<Ctxt> FHEController::convbn3264sx(const Ctxt &in, int layer, int n, double scale, bool timing) {
    auto start = start_time();

    vector<Ctxt> c_rotations;

    int img_width = 16;
    int padding = 1;

    auto digits = context->EvalFastRotationPrecompute(in);

    c_rotations.push_back(
            context->EvalRotate(context->EvalFastRotation(in, -(img_width), context->GetCyclotomicOrder(), digits), -padding));
    c_rotations.push_back(context->EvalFastRotation(in, -img_width, context->GetCyclotomicOrder(), digits));
    c_rotations.push_back(
            context->EvalRotate(context->EvalFastRotation(in, -(img_width), context->GetCyclotomicOrder(), digits), padding));
    c_rotations.push_back(context->EvalFastRotation(in, -padding, context->GetCyclotomicOrder(), digits));
    c_rotations.push_back(in);
    c_rotations.push_back(context->EvalFastRotation(in, padding, context->GetCyclotomicOrder(), digits));
    c_rotations.push_back(
            context->EvalRotate(context->EvalFastRotation(in, (img_width), context->GetCyclotomicOrder(), digits), -padding));
    c_rotations.push_back(context->EvalFastRotation(in, img_width, context->GetCyclotomicOrder(), digits));
    c_rotations.push_back(
            context->EvalRotate(context->EvalFastRotation(in, (img_width), context->GetCyclotomicOrder(), digits), padding));

    vector<Ctxt> applied_filters32;
    vector<Ctxt> applied_filters64;


    Ptxt bias1 = encode(read_values_from_file("../weights/layer" + to_string(layer) + "-conv" + to_string(n) + "bn" + to_string(n) + "-bias1.bin", scale), in->GetLevel(), 8192);
    Ptxt bias2 = encode(read_values_from_file("../weights/layer" + to_string(layer) + "-conv" + to_string(n) + "bn" + to_string(n) + "-bias2.bin", scale), in->GetLevel(), 8192);

    Ctxt finalSum032;
    Ctxt finalSum3264;

    for (int j = 0; j < 32; j++) {
        vector<Ctxt> k_rows032;
        vector<Ctxt> k_rows3264;

        for (int k = 0; k < 9; k++) {
            vector<double> values = read_values_from_file("../weights/layer" + to_string(layer) + "-conv" + to_string(n) + "bn" + to_string(n) + "-ch" +
                                                          to_string(j) + "-k" + to_string(k+1) + ".bin", scale);
            k_rows032.push_back(context->EvalMult(c_rotations[k], encode(values, in->GetLevel(), 8192)));

            values = read_values_from_file("../weights/layer" + to_string(layer) + "-conv" + to_string(n) + "bn" + to_string(n) + "-ch" +
                                           to_string(j+32) + "-k" + to_string(k+1) + ".bin", scale);
            k_rows3264.push_back(context->EvalMult(c_rotations[k], encode(values, in->GetLevel(), 8192)));
        }

        Ctxt sum032 = context->EvalAddMany(k_rows032);
        Ctxt sum3264 = context->EvalAddMany(k_rows3264);

        if (j == 0) {
            finalSum032 = sum032->Clone();
            finalSum032 = context->EvalRotate(finalSum032, -256);
            finalSum3264 = sum3264->Clone();
            finalSum3264 = context->EvalRotate(finalSum3264, -256);
        } else {
            finalSum032 = context->EvalAdd(finalSum032, sum032);
            finalSum032 = context->EvalRotate(finalSum032, -256);
            finalSum3264 = context->EvalAdd(finalSum3264, sum3264);
            finalSum3264 = context->EvalRotate(finalSum3264, -256);
        }

    }

    finalSum032 = context->EvalAdd(finalSum032, bias1);
    finalSum3264 = context->EvalAdd(finalSum3264, bias2);

    if (timing) {
        print_duration(start, "Block " + to_string(layer) + " - convbnSx" + to_string(n));
    }

    return {finalSum032, finalSum3264};
}

vector<Ctxt> FHEController::convbn3264dx(const Ctxt &in, int layer, int n, double scale, bool timing) {
    auto start = start_time();

    vector<Ctxt> applied_filters32;
    vector<Ctxt> applied_filters64;

    Ptxt bias1 = encode(read_values_from_file("../weights/layer" + to_string(layer) + "dx-conv" + to_string(n) + "bn" + to_string(n) + "-bias1.bin", scale), in->GetLevel(), 8192);
    Ptxt bias2 = encode(read_values_from_file("../weights/layer" + to_string(layer) + "dx-conv" + to_string(n) + "bn" + to_string(n) + "-bias2.bin", scale), in->GetLevel(), 8192);

    Ctxt finalSum032;
    Ctxt finalSum3264;

    for (int j = 0; j < 32; j++) {
        vector<Ctxt> k_rows032;
        vector<Ctxt> k_rows3264;

        vector<double> values = read_values_from_file("../weights/layer" + to_string(layer) + "dx-conv" + to_string(n) + "bn" + to_string(n) + "-ch" +
                                                      to_string(j) + "-k" + to_string(1) + ".bin", scale);
        k_rows032.push_back(context->EvalMult(in, encode(values, in->GetLevel(), 8192)));

        values = read_values_from_file("../weights/layer" + to_string(layer) + "dx-conv" + to_string(n) + "bn" + to_string(n) + "-ch" +
                                       to_string(j+32) + "-k" + to_string(1) + ".bin", scale);

        k_rows3264.push_back(context->EvalMult(in, encode(values, in->GetLevel(), 8192)));

        Ctxt sum032 = context->EvalAddMany(k_rows032);
        Ctxt sum3264 = context->EvalAddMany(k_rows3264);

        if (j == 0) {
            finalSum032 = sum032->Clone();
            finalSum032 = context->EvalRotate(finalSum032, -256);
            finalSum3264 = sum3264->Clone();
            finalSum3264 = context->EvalRotate(finalSum3264, -256);
        } else {
            finalSum032 = context->EvalAdd(finalSum032, sum032);
            finalSum032 = context->EvalRotate(finalSum032, -256);
            finalSum3264 = context->EvalAdd(finalSum3264, sum3264);
            finalSum3264 = context->EvalRotate(finalSum3264, -256);
        }

    }

    finalSum032 = context->EvalAdd(finalSum032, bias1);
    finalSum3264 = context->EvalAdd(finalSum3264, bias2);

    if (timing) {
        print_duration(start, "Block " + to_string(layer) + " - convbnDx" + to_string(n));
    }

    return {finalSum032, finalSum3264};
}

Ctxt FHEController::rotsum(const Ctxt &in, int slots) {
    Ctxt result = in->Clone();

    for (int i = 0; i < log2(slots); i++) {
        result = add(result, context->EvalRotate(result, pow(2, i)));
    }

    return result;
}

Ctxt FHEController::rotsum_blocks(const Ctxt &in, int stride, int nblocks) {
    Ctxt result = in->Clone();
    for (int i = 1; i < nblocks; i <<= 1) {
        result = add(result, context->EvalRotate(result, stride * i));
    }
    return result;
}

Ctxt FHEController::rotsum_padded(const Ctxt &in, int slots) {
    Ctxt result = in->Clone();

    for (int i = 0; i < log2(slots); i++) {
        result = add(result, context->EvalRotate(result, slots * pow(2, i)));
    }

    return result;
}

Ctxt FHEController::repeat(const Ctxt &in, int slots) {
    return context->EvalRotate(rotsum(in, slots), -slots + 1);
}

Ptxt FHEController::mask_mod(int n, int level, double custom_val) {
    vector<double> vec;

    for (int i = 0; i < num_slots; i++) {
        if (i % n == 0) {
            vec.push_back(custom_val);
        } else {
            vec.push_back(0);
        }
    }

    return encode(vec, level, num_slots);
}

Ptxt FHEController::mask_from_to(int from, int to, int level) {
    vector<double> vec;

    for (int i = 0; i < num_slots; i++) {
        if (i >= from && i < to) {
            vec.push_back(1);
        } else {
            vec.push_back(0);
        }
    }

    return encode(vec, level, num_slots);
}

void FHEController::bootstrap_precision(const Ctxt &c) {
    cout << "Computing boostrap precision..." << endl;

    Ptxt a = decrypt(c);
    Ptxt b = decrypt(bootstrap(c));

    cout << "Precision: " << to_string(utils::compute_approx_error(a, b)) << endl;
}