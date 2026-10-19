"""Start the prepared Swift lane only after this agent's serial references finish."""
import fcntl,json,os,subprocess,sys,time
from pathlib import Path
r=Path("/home/gopal21/AI_ECE_Tutor/Model_Benchmarks/results/ece2k7-20261018")
lock=(r/"qref_then_swift.lock").open("w")
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
p=r/"qref_then_swift.json"
state={"status":"waiting_for_references","pid":os.getpid()}
def save():
 state["updated_utc"]=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())
 q=p.with_suffix(".tmp");q.write_text(json.dumps(state,indent=2)+"\n");q.replace(p)
save()
while True:
 s=json.loads((r/"qref_status.json").read_text())
 if s.get("status")=="finished":
  break
 try:
  os.kill(s["controller_pid"],0)
 except ProcessLookupError:
  state.update(status="blocked",reason="reference controller stopped without a finished status")
  save()
  raise SystemExit(1)
 time.sleep(20)
args=[sys.executable,str(r/"run_core.py"),"--lane","swift","--ckpt","swift27b-bf16-base","--ckpt","swift27b-nvfp4-base-ukisai"]
with (r/"core_swift_controller.log").open("a") as log:
 child=subprocess.Popen(args,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
state.update(status="swift_started",core_controller_pid=child.pid,command=args,reference_results=s)
save()
