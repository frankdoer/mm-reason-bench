#!/bin/bash
# Download MM-Reason-Bench sample data

set -e

DATA_DIR=${1:-"./data"}
mkdir -p "$DATA_DIR/images" "$DATA_DIR/audio"

echo "MM-Reason-Bench Data Download"
echo "=============================="
echo ""
echo "Note: Full dataset requires access request."
echo "See https://github.com/frankdoer/mm-reason-bench#data-access"
echo ""

# Download sample annotations
if [ ! -f "$DATA_DIR/test.json" ]; then
    echo "Downloading sample annotations..."
    # placeholder - actual data hosted separately
    echo "[]" > "$DATA_DIR/test.json"
    echo "  Created placeholder test.json"
    echo "  Replace with actual annotations after approval."
else
    echo "  test.json already exists, skipping"
fi

echo ""
echo "Data directory: $DATA_DIR"
echo "Done."
