"""Import a paired local export using the same intake as the workbench."""
import argparse
import json
import sys
import data_root
sys.path.insert(0, str(data_root.code_root()/'code'))
from ego_capture import folder_import

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder')
    p.add_argument('--inspect', action='store_true')
    args = p.parse_args()
    data_root.apply()
    cfg = json.loads(data_root.CONFIG.read_text(encoding='utf-8'))
    out = (folder_import.inspect(args.folder) if args.inspect else
           folder_import.import_pair(args.folder, data_root.root(), cfg['minimum_free_bytes']))
    print(json.dumps(out, ensure_ascii=False, indent=2))
