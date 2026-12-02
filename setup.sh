#!/bin/bash
# ==================================================================
#  processFROCC setup: adds the `processFROCC` command to your shell
#  Usage:  ./setup.sh && source ~/.bashrc
# ==================================================================
set -e
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RC="$HOME/.bashrc"
[ -n "${ZSH_VERSION:-}" ] && RC="$HOME/.zshrc"

chmod +x "$DIR/processFROCC.py" "$DIR/config_parser.py" "$DIR"/templates/*.py

if grep -q "# processFROCC setup" "$RC" 2>/dev/null; then
    echo "processFROCC is already set up in $RC"
else
    cat >> "$RC" <<EOF

# processFROCC setup
export PROCESSFROCC_DIR="$DIR"
alias processFROCC="python3 \$PROCESSFROCC_DIR/processFROCC.py"
EOF
    echo "Added processFROCC to $RC"
fi
echo ""
echo "Now run:   source $RC   then   processFROCC --help"
echo ""
echo "The continuation jobs need a Python venv with the packages in requirements.txt, e.g.:"
echo "   python3 -m venv ~/myvenvs/frocc-post && source ~/myvenvs/frocc-post/bin/activate"
echo "   pip install -r $DIR/requirements.txt"
echo "and set [env] python_env = '~/myvenvs/frocc-post/bin/activate' (full path) in your config."
