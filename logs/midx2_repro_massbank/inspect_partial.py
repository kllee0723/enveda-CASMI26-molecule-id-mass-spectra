import struct,zlib,pathlib

def records(path):
 with open(path,'rb') as f:
  while True:
   b=f.read(30)
   if len(b)<30 or b[:4]!=b'PK\x03\x04':break
   v=struct.unpack('<4s5H3I2H',b);name=f.read(v[-2]).decode();f.read(v[-1]);d=f.read(v[7])
   if len(d)<v[7]:break
   if name.endswith('.txt'):
    yield name,(zlib.decompress(d,-15) if v[3]==8 else d).decode('utf-8')
if __name__=='__main__':
 for name,text in records('downloads/MassBank-data-2026.03.zip'):
  if '/AAFC/' in name:
   print(name,text);break
