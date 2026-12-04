"""Local object library CLI. Uses the same operations as the workbench."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'common'))
from node_runtime import configure
configure()
from s015_object_model import main

if __name__ == '__main__':
    commands = ('library-import', 'library', 'export','import-package')
    if len(sys.argv) < 2 or sys.argv[1] in ('-h','--help'):
        print('06 object library: ' + ', '.join(commands) + '. Use COMMAND --help.')
    elif sys.argv[1] not in commands:
        sys.exit('Unknown 06 command: ' + sys.argv[1])
    elif sys.argv[1] in ('export','import-package'):
        from s015_library_package import main as package_main
        if sys.argv[1] == 'import-package':
            sys.argv[1] = 'import'
        sys.exit(package_main())
    else:
        sys.exit(main())
