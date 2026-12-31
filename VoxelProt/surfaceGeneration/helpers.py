import torch
import pykeops
from pykeops.torch import LazyTensor
import torch.nn.functional as F
import numpy
import csv,os
import pandas as pd

def ranges_slices(batch):
    """Helper function for the diagonal ranges function."""
    Ns = batch.bincount()
    indices = Ns.cumsum(0)
    ranges = torch.cat((0 * indices[:1], indices))
    ranges = torch.stack((ranges[:-1], ranges[1:])).t().int().contiguous().to(batch.device)
    slices = (1 + torch.arange(len(Ns))).int().to(batch.device)
    
    return ranges, slices


def diagonal_ranges(batch_x=None, batch_y=None):
  """Encodes the block-diagonal structure associated to a batch vector."""
  if batch_x is None and batch_y is None:
    return None  # No batch processing
  elif batch_y is None:
    batch_y = batch_x  # "symmetric" case
  ranges_x, slices_x = ranges_slices(batch_x)
  ranges_y, slices_y = ranges_slices(batch_y)
  return ranges_x, slices_x, ranges_y, ranges_y, slices_y, ranges_x

def cross(vec1,vec2):
  """Computes cross product of two vectors.
    
    Args:
        vec1: vector 1.
        vec2: vector 2 .
    Returns:
        Tensor: (tensor)the cross product of two vectors 
  """       
  x,y,z=vec1[0],vec1[1],vec1[2]
  u,v,w=vec2[0],vec2[1],vec2[2]
  return torch.tensor([y*w- z*v,z*u - x*w,x*v- y*u ])



def dot(vec1,vec2):
  """Computes dot product of two vectors.
    
    Args:
        vec1: vector 1.
        vec2: vector 2 .
    Returns:the cross product of two vectors 
  """
  x,y,z=vec1[0],vec1[1],vec1[2]
  u,v,w=vec2[0],vec2[1],vec2[2]
  return x*u + y*v + z*w


#evaluation points:
#vote 

def evaluation_points2(model,dataset,label,device="cuda"):

    yes=0
    no=0
    
    for each in dataset:
            inputs=readOctree(each)
            labels=torch.tensor([label]).to(device) 
            outputs = model(inputs,batch_size=labels.shape[0])
            #log_softmax = F.log_softmax(outputs,dim=1)
            #loss = torch.nn.functional.nll_loss(log_softmax, labels)
            pred = torch.argmax(outputs, dim=1)
            if (pred==0).item():
                no=no+1
            else:
                yes=yes+1
            
    if yes>=no:
        pred=torch.tensor([1]).to(device)
    else:
        pred=torch.tensor([0]).to(device) 
    
    return pred.eq(torch.tensor([label]).to(device)).float().mean()


def write_to_txt(lst,file_name):
    file = open(file_name,'w')
    for each in lst:
        file.write(str(each)+"\n")
    file.close()
    

def feathers2CSV(features,address,name):
    os.makedirs(address, exist_ok=True)
    filepath = os.path.join(address, f"{name}.csv")
    
    x_np=features.numpy()
    x_df = pd.DataFrame(x_np)
    x_df.to_csv(filepath, index=False, header=False) 
    
def subsample(x, scale=1.0):
    labels = pykeops.torch.cluster.grid_cluster(x, scale).long()
    C = labels.max() + 1
    x_1 = torch.cat((x, torch.ones_like(x[:, :1])), dim=1)
    D = x_1.shape[1]
    points = torch.zeros_like(x_1[:C])
    points.scatter_add_(0, labels[:, None].repeat(1, D), x_1)
           
    return (points[:, :-1] / points[:, -1:]).contiguous()



def cofactor_neighbor_mask(points, searches, radius):
    """For each point, reproduce any(ns.search(point, radius) for ns in searches).

    Discard points outside a conservative bounding box before calling Bio.PDB.
    Bio.PDB still makes the final radius decision, including all boundary cases.
    """
    xyz = numpy.ascontiguousarray(points.detach().cpu().numpy(), dtype=numpy.float64)
    found = numpy.zeros(len(xyz), dtype=bool)
    limit = numpy.nextafter(float(radius), numpy.inf)
    for ns in searches:
        lo, hi = ns.coords.min(axis=0), ns.coords.max(axis=0)
        possible = ~found
        if radius > 0 and numpy.isfinite(lo).all() and numpy.isfinite(hi).all():
            for axis in range(3):
                # Test distances to the extrema in the same double precision
                # Bio.PDB uses. The expanded limit is only for early rejection.
                col = xyz[:, axis]
                possible &= ~((lo[axis] - col > limit) | (col - hi[axis] > limit))
        for i in numpy.flatnonzero(possible):
            if ns.search(xyz[i], radius):
                found[i] = True
    return found


def negative_box_points(surface, eligible, centers, half_width):
    """Return the original ordered population for each random.sample call."""
    # The original uses Tensor.item() and then Python float subtraction.
    # float64 is important for the inclusive test at exactly +/-half_width.
    xyz = numpy.ascontiguousarray(surface.detach().cpu().numpy(), dtype=numpy.float64)
    boxes = []
    for center in centers:
        inside = eligible.copy()
        for axis, value in enumerate(center.tolist()):
            inside &= numpy.abs(xyz[:, axis] - value) <= half_width
        # Match the initial scan order, including duplicates and overlapping boxes.
        boxes.append([surface[i] for i in numpy.flatnonzero(inside)])
    return boxes


def cloud_attributes(kh, electrostatics, atom_types, size, label):
    """One set of read-only point features and labels for every box of this mode."""
    features = torch.cat([kh, electrostatics, atom_types], dim=1)
    labels = torch.full((size, 1), label, dtype=torch.long)
    return features, labels
