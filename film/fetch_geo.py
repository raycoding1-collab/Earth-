"""Fetch real elevation + Sentinel-2 colour, resampled to local metric grids (north up, x east)."""
import sys, os, json, re, urllib.request, numpy as np, rasterio, mgrs
from rasterio.warp import reproject, Resampling, transform as wtf
from rasterio.transform import from_origin
from rasterio.windows import from_bounds
from concurrent.futures import ThreadPoolExecutor
os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR', CPL_VSIL_CURL_ALLOWED_EXTENSIONS='.tif', AWS_NO_SIGN_REQUEST='YES', GDAL_HTTP_MULTIRANGE='YES', GDAL_HTTP_MAX_RETRY='4')
OUT=os.path.join(os.path.dirname(__file__),'..','data')
# name: lat, lon, dem_extent_m, dem_res, dem source, s2 extent, s2 months, years
S={
 'everest':(27.925,86.895,40000,20,'cop',0,[],[]),
 'fuji':(35.440,138.760,44000,20,'cop',44000,['4','5'],[2020,2021,2022,2023,2024]),
 'moraine':(51.318,-116.195,20000,10,'cop',20000,['8','9'],[2020,2021,2022,2023]),
 'borabora':(-16.505,-151.742,16000,10,'cop',16000,['5','6','7','8','9'],[2019,2020,2021,2022,2023]),
 'canyon':(36.100,-112.060,30000,10,'ned',30000,['6'],[2020,2021,2022,2023]),
 'lofoten':(67.935,13.05,24000,8,'arctic',0,[],[]),
 'uyuni':(-19.83,-67.64,30000,30,'cop',0,[],[]),
}
def get(u):
    for i in range(3):
        try: return urllib.request.urlopen(u,timeout=30).read()
        except Exception as e: err=e
    raise err
def crs(lat,lon): return f'+proj=aeqd +lat_0={lat} +lon_0={lon} +datum=WGS84 +units=m'
def dem_urls(src,lat,lon,ext):
    if src=='arctic':
        xs,ys=[],[]
        g=np.linspace(-ext/2,ext/2,5); X,Y=np.meshgrid(g,g)
        x,y=wtf(crs(lat,lon),'EPSG:3413',X.ravel(),Y.ravel())
        T={(int((b+4e6)//1e5)+1,int((a+4e6)//1e5)+1) for a,b in zip(x,y)}
        return [f'https://pgc-opendata-dems.s3.us-west-2.amazonaws.com/arcticdem/mosaics/v4.1/10m/{r:02d}_{c:02d}/{r:02d}_{c:02d}_10m_v4.1_dem.tif' for r,c in T]
    d=ext/2/111000*1.05; dl=d/np.cos(np.radians(lat)); u=[]
    for la in range(int(np.floor(lat-d)),int(np.floor(lat+d))+1):
        for lo in range(int(np.floor(lon-dl)),int(np.floor(lon+dl))+1):
            if src=='cop':
                n=f"Copernicus_DSM_COG_10_{'N' if la>=0 else 'S'}{abs(la):02d}_00_{'E' if lo>=0 else 'W'}{abs(lo):03d}_00_DEM"
                u.append(f'https://copernicus-dem-30m.s3.amazonaws.com/{n}/{n}.tif')
            else:
                n=f"n{la+1:02d}w{-lo:03d}"; u.append(f'https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/13/TIFF/current/{n}/USGS_13_{n}.tif')
    return u
def warp(url,lat,lon,ext,res,bands=1,rs=Resampling.cubic,dtype='float32'):
    n=int(ext/res); T=from_origin(-ext/2,ext/2,res,res); out=np.zeros((bands,n,n),dtype)
    if dtype=='float32': out[:]=np.nan
    with rasterio.open('/vsicurl/'+url) as d:
        g=np.linspace(-ext/2,ext/2,9); X,Y=np.meshgrid(g,g); x,y=wtf(crs(lat,lon),d.crs,X.ravel(),Y.ravel())
        m=abs(d.transform.a)*20
        w=from_bounds(min(x)-m,min(y)-m,max(x)+m,max(y)+m,d.transform).round_offsets().round_lengths().intersection(rasterio.windows.Window(0,0,d.width,d.height))
        a=d.read(list(range(1,bands+1)),window=w).astype(dtype); nd=d.nodata
        if dtype=='float32' and nd is not None: a[a==nd]=np.nan
        reproject(a,out,src_transform=d.window_transform(w),src_crs=d.crs,dst_transform=T,dst_crs=crs(lat,lon),resampling=rs,src_nodata=np.nan if dtype=='float32' else None,dst_nodata=np.nan if dtype=='float32' else None)
    return out
def dem(name):
    lat,lon,ext,res,src,*_=S[name]; o=None
    for u in dem_urls(src,lat,lon,ext):
        try: a=warp(u,lat,lon,ext,res)[0]
        except Exception as e: print(name,'miss',u[-50:],str(e)[:80]); continue
        o=a if o is None else np.where(np.isfinite(o),o,a)
    print(name,'dem',o.shape,'nan%',round(100*np.isnan(o).mean(),2),'range',np.nanmin(o),np.nanmax(o),flush=True)
    np.savez_compressed(f'{OUT}/{name}_dem.npz',h=np.nan_to_num(o,nan=np.nanmin(o)).astype('float32'),res=res,ext=ext)
def s2(name):
    lat,lon,_,_,_,ext,months,years=S[name]
    if not ext: return
    t=mgrs.MGRS().toMGRS(lat,lon,MGRSPrecision=0); z,b,sq=re.match(r'(\d+)(\w)(\w\w)',t).groups()
    B='https://sentinel-cogs.s3.us-west-2.amazonaws.com/'; keys=[]
    def ls(ym):
        p=f'sentinel-s2-l2a-cogs/{int(z)}/{b}/{sq}/{ym[0]}/{ym[1]}/'
        return re.findall(r'<CommonPrefixes><Prefix>([^<]+)',get(B+f'?list-type=2&prefix={p}&delimiter=/').decode())
    with ThreadPoolExecutor(12) as ex:
        for k in ex.map(ls,[(y,m) for y in years for m in months]): keys+=k
        def cc(k):
            try:
                j=json.loads(get(B+k+k.split('/')[-2]+'.json')); q=j['properties']; return (q.get('eo:cloud_cover',99)+q.get('s2:nodata_pixel_percentage',q.get('sentinel:data_coverage') and 100-q['sentinel:data_coverage'] or 0)*.5,k)
            except Exception: return (999,k)
        r=sorted(ex.map(cc,keys))
        print(name,t,len(keys),r[:4],flush=True)
        # judge the actual site window, not the whole 110 km tile
        def tr(ck):
            try: a=warp(B+ck[1]+'TCI.tif',lat,lon,ext,100,3,Resampling.average,'uint8'); v=a.max(0); return ((v==0).mean()*300+(a.min(0)>200).mean()*100,ck[1])
            except Exception as e: return (999,ck[1])
        best=sorted(ex.map(tr,r[:12]))
    print(name,'site-best',best[:3],flush=True)
    a=warp(B+best[0][1]+'TCI.tif',lat,lon,ext,10,3,Resampling.cubic,'uint8')
    if (a.max(0)==0).mean()>.01:   # site straddles tiles: same-day neighbours share the light
        date=best[0][1].split('/')[-2].split('_')[2]; y,m=date[:4],str(int(date[4:6])); d=ext/2/111000; dl=d/np.cos(np.radians(lat))
        for q in {mgrs.MGRS().toMGRS(lat+i*d,lon+k*dl,MGRSPrecision=0) for i in(-1,0,1) for k in(-1,0,1)}-{t}:
            z2,b2,s2_=re.match(r'(\d+)(\w)(\w\w)',q).groups()
            for k in re.findall(r'<CommonPrefixes><Prefix>([^<]+)',get(B+f'?list-type=2&prefix=sentinel-s2-l2a-cogs/{int(z2)}/{b2}/{s2_}/{y}/{m}/&delimiter=/').decode()):
                if date in k:
                    c=warp(B+k+'TCI.tif',lat,lon,ext,10,3,Resampling.cubic,'uint8'); h=a.max(0)==0; a[:,h]=c[:,h]; print(name,'filled from',k,(a.max(0)==0).mean(),flush=True)
    from PIL import Image; Image.fromarray(a.transpose(1,2,0)).save(f'{OUT}/{name}_s2.jpg',quality=95)
if __name__=='__main__':
    f,n=sys.argv[1:3]; globals()[f](n)
