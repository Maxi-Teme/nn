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

# id  title
books="
39713 Poincare - The Foundations of Science
57359 Venn - The Logic of Chance
18440 Jevons - Logic, Deductive and Inductive
16449 Conant - The Number Concept
22599 Smith and Karpinski - The Hindu-Arabic Numerals
26481 Cutler - The Romance of Mathematics
201 Abbott - Flatland
"

echo "$books" | while read -r id title; do
    [ -z "$id" ] && continue
    file="$dir/pg$id.txt"
    if [ -s "$file" ]; then
        echo "have   $title"
        continue
    fi
    echo "fetch  $title"
    curl --fail --location --silent --show-error \
        --output "$file" "https://www.gutenberg.org/ebooks/$id.txt.utf-8"
    # Be polite to Gutenberg's servers.
    sleep 2
done

du -sh "$dir"
