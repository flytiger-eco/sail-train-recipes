import sys,os,random,json,time
from pathlib import Path
A=Path(os.environ["A"])
lab=A/"customer_scope/isaaclab"
sys.path[:0]=[str(A/"warp117_src"),"/deps"]+[str(p) for p in sorted((lab/"source").glob("isaaclab*")) if p.is_dir()]
import numpy as np,torch,warp as wp
wp.config.kernel_cache_dir="/cache"
wp.set_device("cuda:0")
import isaaclab.sim as sim_utils
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.assets import RigidObjectCfg,AssetBaseCfg
from isaaclab.sensors.camera import CameraCfg
from isaaclab_newton.physics import NewtonCfg
from isaaclab_newton.renderers import NewtonWarpRendererCfg
from isaaclab.utils.version import has_kit
print("KIT",has_kit())
sim_cfg=sim_utils.SimulationCfg(device="cuda:0",physics=NewtonCfg(num_substeps=2),visualizer_cfgs=[],create_stage_in_memory=True)
sim=sim_utils.SimulationContext(sim_cfg)
print("SIM",sim)
cfg=InteractiveSceneCfg(num_envs=1,env_spacing=20.)
ground=next(Path('/task/assets').rglob("default_ground_plane.usda"))
cfg.ground=AssetBaseCfg(prim_path="/World/defaultGroundPlane",spawn=sim_utils.GroundPlaneCfg(usd_path=str(ground)))
cfg.light=AssetBaseCfg(prim_path="/World/Light",spawn=sim_utils.DistantLightCfg(intensity=3000.,color=(.75,.75,.75)))
random.seed(83)
np.random.seed(83)
src=(lab/"scripts/tutorials/04_sensors/run_usd_camera.py").read_text()
import textwrap, hashlib
assert hashlib.sha256(src.encode()).hexdigest()=="41c3b5346507f075fa26d01370bfae122f9ed544e3719b3b76a07e64bbef8c84"
body=textwrap.dedent(src[src.index("    for i in range(8):"):src.index('        scene_entities[f"rigid_object')])
body=body.replace('/World/Objects/', '{{ENV_REGEX_NS}}/Objects/')+'    setattr(cfg,f"rigid_object{i}",obj_cfg)\n'
exec(body)
from pxr import UsdGeom,UsdPhysics
def mesh_cone(path,cfg,*args,**kw):
    prim=sim_utils.spawn_cone(path,cfg,*args,**kw)
    p=prim.GetStage().GetPrimAtPath(str(prim.GetPath())+'/geometry/mesh')
    assert p.GetTypeName()=='Cone'
    r,h=cfg.radius,cfg.height/2
    p.SetTypeName('Mesh')
    m=UsdGeom.Mesh(p)
    n=48
    t=np.arange(n)*2*np.pi/n
    vertices=[(float(r*np.cos(a)),float(r*np.sin(a)),-h) for a in t]+[(0.,0.,h),(0.,0.,-h)]
    faces=[v for i in range(n) for v in (i,(i+1)%n,n,(i+1)%n,i,n+1)]
    m.CreatePointsAttr(vertices)
    m.CreateFaceVertexCountsAttr([3]*(2*n))
    m.CreateFaceVertexIndicesAttr(faces)
    m.CreateSubdivisionSchemeAttr('none')
    UsdPhysics.MeshCollisionAPI.Apply(p).CreateApproximationAttr('convexHull')
    return prim
for i in range(8):
    obj=getattr(cfg,f'rigid_object{i}')
    if isinstance(obj.spawn,sim_utils.ConeCfg):obj.spawn.func=mesh_cone
block = int(os.environ.get("CAMERA_BLOCK_DIM") or 64)
if block not in (64, 256, 384):
    raise ValueError("Expected CAMERA_BLOCK_DIM of 64, 256 or 384")
print("Camera kernel block dimension", block)
def make_sensor(i):
    return CameraCfg(prim_path=f"{{ENV_REGEX_NS}}/Origin_{i:02}/CameraSensor",update_period=0,height=480,width=640,
            data_types=['rgb','distance_to_image_plane','normals','semantic_segmentation','instance_segmentation'],
            renderer_cfg=NewtonWarpRendererCfg(kernel_block_dim=block, enable_shadows=True,
                colorize_semantic_segmentation=False,colorize_instance_segmentation=False),
            spawn=sim_utils.PinholeCameraCfg(focal_length=24.,focus_distance=400.,horizontal_aperture=20.955,clipping_range=(.1,1.e5)))
cfg.left=make_sensor(0)
cfg.right=make_sensor(1)
scene=InteractiveScene(cfg)
print('SCENE',scene)
sim.reset()
cams=[scene['left'],scene['right']]
print('LABELS',list(cams[0]._renderer.backend.model.shape_label))
for cam,x in zip(cams,(2.5,-2.5)):
    cam.set_world_poses_from_view(torch.tensor([[x,x,2.5]],device=sim.device),torch.zeros((1,3),device=sim.device))
def host(v):
    if hasattr(v,'torch'):v=v.torch
    if hasattr(v,'detach'):v=v.detach().cpu()
    return v.numpy().copy()
def serial(v):
    if isinstance(v,dict):return {str(k):serial(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return list(map(serial,v))
    return v
model=cams[0]._renderer.backend.model
print("MODEL",model.body_count,model.world_count,model.device,sim.get_physics_dt())
print("BODIES",list(model.body_label))
assert model.body_count==8
Path('labels.json').write_text(json.dumps(list(model.shape_label)))
sim.stage.GetRootLayer().Export('/out/scene.usda')
ms=[]
def remap(frame,cam):
    # Newton adds a non-USD _visual shape for a convex-hull collision mesh.
    # Resolve it to the same USD instance using the nearest registered ancestor.
    global tables
    if tables is None:
        meta=serial(cam.data.info)
        info=meta['instance_segmentation']
        classes={v['class']:int(k) for k,v in meta['semantic_segmentation']['idToLabels'].items()}
        instances={v:int(k) for k,v in info['idToLabels'].items() if v.startswith('/')}
        assert len(instances)==8
        rows=[]
        for label in model.shape_label:
            match=[k for k in instances if label.startswith(k+'/') or label==k]
            idx=instances[max(match,key=len)] if match else 1
            cls=classes[info['idToSemantics'][str(idx)]['class']]
            rows.append((cls,idx,idx-1))
        tables=torch.tensor(rows+[(0,0,0)],device=sim.device,dtype=torch.int32)
        Path('mapping.json').write_text(json.dumps(rows))
    raw=wp.to_torch(cam._render_data.outputs.shape_index_image).reshape(1,480,640).long()
    packed=tables[torch.where(raw<len(model.shape_label),raw,-1)]
    return {**frame,'semantic_segmentation':packed[...,0:1],'instance_segmentation':packed[...,1:2],
        'object_id':packed[...,2:3]}
tables=None
for n in range(1,101):
    torch.cuda.synchronize()
    t=time.perf_counter()
    sim.step()
    scene.update(sim.get_physics_dt())
    frames=[remap(cam.data.output,cam) for cam in cams]
    torch.cuda.synchronize()
    ms.append(1000*(time.perf_counter()-t))
    if n in (1,5,20,50,100):
        a={k:np.concatenate([host(f[k]) for f in frames]) for k in frames[0]}
        a['shape']=np.stack([host(cam._render_data.outputs.shape_index_image).reshape(480,640) for cam in cams])
        for k,field in [('K','intrinsic_matrices'),('cam','pos_w'),('rot','quat_w_ros')]:
            a[k]=np.concatenate([host(getattr(cam.data,field)) for cam in cams])
        a['poses']=np.stack([host(scene[f'rigid_object{i}'].data.root_link_pose_w).reshape(7) for i in range(8)])
        a["body_q"]=sim.physics_manager.backend.state_0.body_q.numpy().copy()
        assert np.allclose(a["poses"],a["body_q"],atol=1e-5)
        print("HEIGHT",n,a["body_q"][:,2])
        print("FRAME",n,[(k,v.shape,float(v.max())) for k,v in a.items()],np.unique(a["shape"]),a['poses'][:,2])
        Path(f'info{n}.json').write_text(json.dumps(serial(cams[0].data.info),default=str))
        np.savez_compressed(f'f{n}.npz',**a)
Path('ms.json').write_text(json.dumps(ms))
print('DONE',np.mean(ms[10:]))
sim.stop()
sim.clear_instance()
