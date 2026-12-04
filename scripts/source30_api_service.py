"""Independent loopback service for source 02/03 30 Hz work only."""
import json
from pathlib import Path
import re
import secrets
import sys
from http.server import ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

ROOT=Path(__file__).resolve().parents[1]
HERE=ROOT/'outputs/toporetarget-human-pilot-20261026/viewer/local-service'
VIEW=HERE.parent
sys.path.insert(0,str(HERE))
from service import JobService, make_handler, load_service_config, save_json


def main():
    config=load_service_config(HERE/'service-config.json')
    sys.path.insert(0,str(ROOT/'scripts')); import data_root   # job state is data (mirror layout, 2026-12-02)
    config['state_root']=str(data_root.data_dir(HERE)/'source30-jobs')
    from workflow_method_registry import enable_persistence
    enable_persistence()
    config['refresh_review_indexes']=False
    config['worker_enabled']=True
    state_dir=data_root.data_dir(HERE)
    config_path=state_dir/'source30-service-config.json'
    save_json(config_path,config)
    token=secrets.token_urlsafe(32)
    service=JobService(config_path,token)
    Base=make_handler(service)
    class RestrictedHandler(Base):
        def do_GET(self):
            path=urlsplit(self.path).path
            if path=='/api/source30/health':
                if self.guard(authentication=False):self.respond(200,{'service':'source30','status':'ok'})
            elif path=='/api/source30/jobs':
                if not self.guard():
                    return
                clip=parse_qs(urlsplit(self.path).query).get('clip',[''])[0]
                try:
                    self.respond(200,service.source30_jobs(clip))
                except (OSError,ValueError,KeyError) as error:
                    self.respond(400,{'error':str(error)})
            elif re.fullmatch(r'/api/jobs/[a-f0-9]{16}',path):super().do_GET()
            else:self.respond(404,{'error':'route_not_found'})
        def do_POST(self):
            path=urlsplit(self.path).path
            if path=='/api/source30' or re.fullmatch(r'/api/jobs/[a-f0-9]{16}/cancel',path):super().do_POST()
            else:self.respond(404,{'error':'route_not_found'})
    server=ThreadingHTTPServer(('127.0.0.1',0),RestrictedHandler)
    server.daemon_threads=True
    api={'baseUrl':'http://127.0.0.1:'+str(server.server_port),'token':token,'pollMs':1000}
    viewer_data=data_root.viewer_data()
    viewer_data.mkdir(parents=True, exist_ok=True)
    temp=viewer_data/'source30-api-config.js.tmp'
    temp.write_text('window.REVIEW_SOURCE30_API='+json.dumps(api)+';\n',encoding='utf8')
    temp.replace(viewer_data/'source30-api-config.js')
    save_json(state_dir/'source30-service-pid.json',dict(pid=__import__('os').getpid(),port=server.server_port,script=str(Path(__file__).resolve())))
    print('source30 service ready on loopback',flush=True)
    try:server.serve_forever(poll_interval=.5)
    finally:service.stopped=True;server.server_close()

if __name__=='__main__':main()
