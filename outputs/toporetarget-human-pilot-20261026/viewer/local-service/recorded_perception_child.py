"""One recorded-perception row (pipeline_recording_perception) in its own process (started by batch_jobs).

Usage: python recorded_perception_child.py <scripts dir> <segment identity json> <stage> <method> <manifest path>
Runs workflow_recorded_perception.run for the segment and, when complete, publish_current, exactly as the batch
thread did before; prints 'PERCEPTION-REPORT {status, reason, warnings}' as its last line. The parent stops it on
cancel or past the hard limit.
"""
import json
import sys
from pathlib import Path


def main(argv):
    sys.path.insert(0, argv[1])
    from workflow_segments import Segments
    from workflow_recorded_perception import run, publish_current
    identity, stage, method, path = json.loads(argv[2]), argv[3], argv[4], Path(argv[5])
    segments = Segments()
    segment = segments.resolve(identity)
    try:
        result = run(segment, segments.registry, stage, method, path)
        if result['status'] == 'complete':
            publish_current(segment, segments.registry, result)
        report = dict(status=result['status'], reason=result.get('reason'), warnings=result.get('warnings') or [])
    except Exception as error:                  # reported to the batch row; the traceback stays in the log
        import traceback
        traceback.print_exc()
        report = dict(status='failed', reason=f'{type(error).__name__}: {error}', warnings=[])
    print('PERCEPTION-REPORT ' + json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main(sys.argv)
