#--------------------------------------------------------------------- 
#    Maximum Volume of a tetrahedron (given area of each side) 
#    Eliminate x,y,z,w 
#    a,b,c,d are of each side, T-is a square of a volume 
TetrahedronProblem:=proc()
local prb, T,a,b,c,d,x,y,z;
  prb['polynomials'] := [   	
    y*z + z*w + w*y - a, 	
    z*x + x*w + w*z - b, 	
    w*x + x*y + y*w - c, 	
    x*y + y*z + z*x - d, 	
    2*(x*y*z + y*z*w + z*w*x + w*x*y) - 9*T 
  ]; 
  prb['variables'] := ['x','y','z','w']; 
  prb['parameters'] := ['a','b','c','d','T'];
  prb['nickname'] := "TetrahedronVol";
  prb['pname'] := "Max volume Tetrahedron";
  prb['desc'] := "Maximum Volume Tetrahedron given face areas";
  eval(prb);
end: