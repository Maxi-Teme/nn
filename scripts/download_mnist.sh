#!/bin/sh
# Downloads MNIST (about 11 MB compressed, 55 MB unpacked) into
# data/mnist/ (or the folder given as the first argument) for the mnist
# example:
#
#   sh scripts/download_mnist.sh
#   cargo run --release --example mnist -- --model mlp
#
# The files come from Google's public mirror of Yann LeCun's original
# files (the original site often refuses downloads).
set -eu

dir="${1:-data/mnist}"
mirror="https://storage.googleapis.com/cvdf-datasets/mnist"
mkdir -p "$dir"

for name in train-images-idx3-ubyte train-labels-idx1-ubyte \
    t10k-images-idx3-ubyte t10k-labels-idx1-ubyte; do
    if [ -f "$dir/$name" ]; then
        echo "have $dir/$name"
        continue
    fi
    echo "downloading $name"
    curl -sSfL "$mirror/$name.gz" | gunzip > "$dir/$name.part"
    mv "$dir/$name.part" "$dir/$name"
done
