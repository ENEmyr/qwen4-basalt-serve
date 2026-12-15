#!/usr/bin/env bash
# Build Basalt for the A100 (sm_80) on a Colab VM. It writes /content/basalt-a100.tar.gz, and takes about 10 minutes.
# Official Basalt runs only on Blackwell. The Basalt-Ampere fork adds RTX 30 cards (sm_86), and its kernels also
# compile for sm_80 when the version checks let them.
# Run from colab/ with:
#   colab ssh -s qwen -- 'cat > /content/build_a100.sh' < build_a100.sh
#   colab ssh -s qwen -- 'nohup bash /content/build_a100.sh > /content/build.log 2>&1 &' </dev/null
#   colab download -s qwen /content/basalt-a100.tar.gz basalt-a100.tar.gz
#   sha256sum basalt-a100.tar.gz > basalt-a100.tar.gz.sha256
#   gh release upload basalt-a100-v0.7.2-ampere.1 basalt-a100.tar.gz --clobber
set -euo pipefail
COMMIT=a9e0d930aff45fe4e0ab9fe926a65cf43d31ea84 # v0.7.2-ampere.1

cd /content
rm -rf basalt-ampere pkg
git clone -q https://github.com/dunkman/Basalt-Ampere basalt-ampere
cd basalt-ampere
git checkout -q "$COMMIT"
grep -rl "BASALT_CUDA_CC >= 86" src | xargs sed -i 's/BASALT_CUDA_CC >= 86/BASALT_CUDA_CC >= 80/'
sed -i 's/\^(86|89|120|121)\$/^(80|86|89|120|121)$/' cmake/target_arch.cmake
grep -q '(80|86|89|120|121)' cmake/target_arch.cmake # sed does not fail when the pattern is gone

pip install -q ninja
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=80 -DBASALT_MODELS=qwen4exp -DBUILD_TESTING=OFF
cmake --build build

pkg=/content/pkg/basalt-a100
mkdir -p "$pkg/bin"
strip -o "$pkg/bin/basalt" bin/basalt
cp -r serve tools data requirements.txt LICENSE THIRD_PARTY_LICENSES "$pkg/"
git diff > "$pkg/a100.patch"
tar czf /content/basalt-a100.tar.gz -C /content/pkg basalt-a100
echo "done: /content/basalt-a100.tar.gz"
