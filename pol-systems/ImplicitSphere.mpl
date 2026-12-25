#--------------------------------------------------------------------- 
# Implicitization of a sphere.  
#    Eliminate r,s 
ImplicitSphere := proc()
local prb, x, y,z,r,s;
  prb['nickname'] := "ImplicitSphere";
  prb['pname'] := "Implicitization of the sphere";
  prb['desc'] := "Implicitization of the sphere";
  prb['polynomials'] := [
  	x*(r^2+1)-(r^2-1),
 	y*(r^2+s^2)*(r^2+1)-4*r^2*s,
 	z*(r^2+s^2)*(r^2+1)-2*r*(r^2-s^2)
  ];
  prb['variables'] := [r,s];
  prb['parameters'] := [x,y,z];
  eval(prb);
end proc: