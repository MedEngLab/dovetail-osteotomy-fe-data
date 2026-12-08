"""Low-overhead wall-clock timings for complete configured-engine stages."""
import datetime
import json
import os
from pathlib import Path
import time

_records=[]


def timed(label,function,*args,**kwargs):
    started=time.perf_counter()
    record={'stage':label,'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'status':'STARTED'}
    print(f'STAGE: {label}',flush=True)
    try:
        result=function(*args,**kwargs)
        record['status']='COMPLETED'
        return result
    except BaseException as exc:
        record.update(status='FAILED',error=type(exc).__name__+': '+str(exc))
        raise
    finally:
        record['wall_seconds']=time.perf_counter()-started
        _records.append(record)
        destination=Path(os.environ['FEMUR_MODEL_RUNTIME']).parent/'analysis_timings.json'
        temporary=destination.with_suffix('.tmp')
        temporary.write_text(json.dumps({'timings':_records},indent=2)+'\n',encoding='utf-8')
        temporary.replace(destination)
        print(f'STAGE {record["status"]}: {label} | {record["wall_seconds"]:.2f} s',flush=True)
