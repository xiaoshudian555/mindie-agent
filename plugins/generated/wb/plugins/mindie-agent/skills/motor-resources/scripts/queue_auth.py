# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Device-confirmed portal access; private local state and bundled public trust.
No credentials are returned to the model or passed as command arguments.
"""
import contextlib,email.utils,hashlib,hmac,json,os,ssl,stat,tempfile,time,urllib.error,urllib.request,urllib.parse
from pathlib import Path

class AccessError(Exception):
 def __init__(self,code,data):self.code,self.data=code,data

class Client:
 def __init__(self,url=None):
  profile_path=Path(__file__).parent/'portal-default.json'
  profile=json.loads(profile_path.read_text(encoding='utf-8')) if profile_path.is_file() else {}
  default_url=(profile.get('url') or '').rstrip('/')
  self.response_time=time.time()
  self.url=(url or os.environ.get('MOTOR_QUEUE_URL') or default_url).rstrip('/')
  if not self.url:raise ValueError('portal URL is not configured; set MOTOR_QUEUE_URL or provide a local portal-default.json')
  if not self.url.startswith('https://') or urllib.parse.urlsplit(self.url).username or urllib.parse.urlsplit(self.url).path:raise ValueError('portal URL must be an HTTPS origin')
  ca=os.environ.get('MOTOR_QUEUE_CA_FILE')
  if ca:context=ssl.create_default_context(cafile=ca)
  elif profile.get('ca_pem') and self.url==default_url:context=ssl.create_default_context(cadata=profile['ca_pem'])
  else:context=ssl.create_default_context()
  self.opener=urllib.request.build_opener(urllib.request.ProxyHandler({}),urllib.request.HTTPSHandler(context=context),NoRedirect())
  platform_data=Path(os.environ.get('LOCALAPPDATA') or (Path.home()/'AppData'/'Local')) if os.name=='nt' else Path(os.environ.get('XDG_DATA_HOME') or (Path.home()/'.local'/'share'))
  base=Path(os.environ.get('MOTOR_QUEUE_STATE_DIR') or platform_data/'mindie-agent/resource-queue')
  self.directory=base/hashlib.sha256(self.url.encode()).hexdigest()[:16]
 def call(self,path,data=None,token=None,idem=None):
  headers={'Content-Type':'application/json'}
  if token:headers['Authorization']='Bearer '+token
  if idem:headers['Idempotency-Key']=idem
  request=urllib.request.Request(self.url+path,data=json.dumps(data).encode() if data is not None else None,headers=headers)
  try:
   with self.opener.open(request,timeout=25) as response:
    value=json.load(response);self.response_time=email.utils.parsedate_to_datetime(response.headers['Date']).timestamp();return value
  except urllib.error.HTTPError as error:
   try:value=json.load(error)
   except (ValueError,UnicodeError):value={'error':'portal returned HTTP '+str(error.code)}
   raise AccessError(error.code,value) from None
 @contextlib.contextmanager
 def lock(self):
  # All authentication state changes and refresh rotation serialize per origin.
  self.directory.mkdir(parents=True,exist_ok=True,mode=0o700)
  if self.directory.is_symlink() or (hasattr(os,'getuid') and self.directory.stat().st_uid!=os.getuid()):raise ValueError('untrusted credential directory')
  os.chmod(self.directory,0o700)
  fd=os.open(self.directory/'access.lock',os.O_CREAT|os.O_RDWR|getattr(os,"O_NOFOLLOW",0),0o600)
  try:
   if os.name=='nt':
    import msvcrt
    os.write(fd,b'0');os.lseek(fd,0,0);msvcrt.locking(fd,msvcrt.LK_LOCK,1)
   else:
    import fcntl
    fcntl.flock(fd,fcntl.LOCK_EX)
   yield
  finally:
   if os.name=='nt':os.lseek(fd,0,0);msvcrt.locking(fd,msvcrt.LK_UNLCK,1)
   os.close(fd)
 def load(self,name):
  path=self.directory/name
  if not path.exists():return None
  if path.is_symlink() or (hasattr(os,'getuid') and path.stat().st_uid!=os.getuid()) or (os.name!='nt' and stat.S_IMODE(path.stat().st_mode)&0o077):raise ValueError('credential file must be owned by you and mode 0600')
  return json.loads(path.read_text())
 def local_expiry(self,value):
  return {**value,'_local_expires_at':time.time()+max(0,value['expires_at']-self.response_time-1)}
 def save(self,name,value):
  fd,path=tempfile.mkstemp(prefix='.access-',dir=self.directory)
  try:
   with os.fdopen(fd,'w') as f:json.dump(value,f);f.flush();os.fsync(f.fileno())
   os.replace(path,self.directory/name)
  finally:
   if os.path.exists(path):os.unlink(path)
 def invalidate(self,token):
  with self.lock():
   pair=self.load('credentials.json')
   current=pair.get('access_token') if isinstance(pair,dict) else None
   if isinstance(current,str) and hmac.compare_digest(current,token):(self.directory/'credentials.json').unlink(missing_ok=True)
 def access(self,label,session,wait=0):
  legacy=os.environ.get('MOTOR_QUEUE_TOKEN_FILE')
  if legacy:return Path(legacy).read_text().strip(),None
  deadline=time.monotonic()+wait
  while True:
   with self.lock():
    pair=self.load('credentials.json')
    if pair:
     if pair.get('_local_expires_at',pair['expires_at'])>time.time()+60:return pair['access_token'],None
     try:pair=self.call('/api/agent/refresh',{'refresh_token':pair['refresh_token']})
     except AccessError as e:
      if e.code in (401,403):(self.directory/'credentials.json').unlink(missing_ok=True)
      raise
     self.save('credentials.json',self.local_expiry(pair));return pair['access_token'],None
    pending=self.load('pending.json')
    if pending and pending.get('_local_expires_at',pending['expires_at'])<=time.time():
     (self.directory/'pending.json').unlink(missing_ok=True);pending=None
    if not pending:
     pending=self.local_expiry(self.call('/api/device/start',{'label':label,'session_id':session}));pending['next_poll']=time.time()+3;self.save('pending.json',pending)
    elif pending.get('next_poll',0)<=time.time():
     # Persist polling interval before the request, including unknown replies.
     pending['next_poll']=time.time()+3;self.save('pending.json',pending)
     try:result=self.call('/api/device/poll',{'device_code':pending['device_code']})
     except AccessError as e:
      if e.code in (401,403):(self.directory/'pending.json').unlink(missing_ok=True)
      if e.code!=429:raise
     else:
      if result['status']=='connected':
       self.save('credentials.json',self.local_expiry(result));(self.directory/'pending.json').unlink(missing_ok=True);return result['access_token'],None
    safe={k:pending[k] for k in ('verification_uri','user_code','expires_at')};safe.update(connection_required=True,message='请打开链接，用本人网页账号登录并核对代码后确认；随后再次调用即可。')
   if time.monotonic()>=deadline:return None,safe
   time.sleep(min(3,max(0,deadline-time.monotonic())))

class NoRedirect(urllib.request.HTTPRedirectHandler):
 def redirect_request(self,*args,**kwargs):raise AccessError(400,{'error':'portal redirects are not allowed; verify the configured origin'})
