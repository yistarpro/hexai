// Generate the stored part of the ER20 key material: the CKKS context and the public, secret,
// and multiplication keys, written to ../keys_er20/ (run from a build directory).
//
// This is the same call as `LowMemoryFHEResNet20 generate_keys 5`, minus the rotation-key
// serialization: ER20 generates its rotation and bootstrapping keys on the fly at run time,
// so serializing them (tens of GB at ring dimension 2^17) is unnecessary.
//
// Parameters (see README): ring dimension 2^17, 47-bit scaling factor, 48-bit first modulus,
// bootstrapping level budget {4,4}, three key-switching digits, multiplicative depth 2500/47 = 53.
// The ReLU degree stored with the context (59) is overridden by the 128x128 mode, which uses the
// degree-119 interpolant unless "relu N" is given on the command line.
#include "FHEController.h"
#include <iostream>

FHEController controller;

int main() {
    controller.parameters_folder = "keys_er20";
    controller.generate_context(17, 48, 47, 3, 4, 4, 59, true, true);
    std::cout << "context + keys written to ../keys_er20" << std::endl;
    return 0;
}
