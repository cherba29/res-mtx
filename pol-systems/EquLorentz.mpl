#--------------------------------------------------------------------- 
# Equilibrium of a Lorentz system. 
#     Eliminate x,y,z  
EquLorentz := proc()
local prb, x,y,z,t,a;
  prb['polynomials'] := [
  	y*(z-t)-x-a,
 	z*(t-x)-y+a,
 	t*(x-y)-z+a,
 	x*(y-z)-t+a
  ];
  prb['variables'] := ['x','y','z'];
  prb['parameters'] := ['a','t'];
  prb['nickname'] := "EquLorentz";
  prb['pname'] := "Equilibrium of a Lorentz system";
  prb['desc'] := "Equilibrium of a Lorentz system";  
  eval(prb);
end proc: