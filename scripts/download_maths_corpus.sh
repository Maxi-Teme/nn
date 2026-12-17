#!/bin/sh
# Downloads about 4 MB of public-domain mathematical prose from Project
# Gutenberg into data/corpus/maths/, one .txt file per book. Point any
# corpus example at the folder:
#
#   sh scripts/download_maths_corpus.sh
#   cargo run --release --example embeddings data/corpus/maths
#
# Only books with a plain-text edition are listed; Gutenberg's maths books
# that exist only as LaTeX or PDF are left out.
set -eu

dir="data/corpus/maths"
mkdir -p "$dir"

# The examples download the same books when run without a corpus path;
# keep this list in step with DEFAULT_BOOKS in examples/common/mod.rs.
# id  file name
books="
39713 poincare-foundations-of-science
57359 venn-logic-of-chance
18440 jevons-logic-deductive-and-inductive
16449 conant-number-concept
22599 smith-karpinski-hindu-arabic-numerals
26481 cutler-romance-of-mathematics
201 abbott-flatland
"

echo "$books" | while read -r id name; do
    [ -z "$id" ] && continue
    file="$dir/$name.txt"
    if [ -s "$file" ]; then
        echo "have   $name"
        continue
    fi
    echo "fetch  $name"
    curl --fail --location --silent --show-error \
        --output "$file" "https://www.gutenberg.org/ebooks/$id.txt.utf-8"
    # Be polite to Gutenberg's servers.
    sleep 2
done

du -sh "$dir"
