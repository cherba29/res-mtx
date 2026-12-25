# Cubic surface Implicitization 
# Eliminate s,t  
ImplicitCubic := proc()
local prb, s,t,x,y,z;
  prb['polynomials'] := [
  	t^3-3*s*t-s^3-s+x,
 	t*s^2-3*t+1-y,
 	2*t^3-5*s*t+t-s^3-z
  ];
  prb['variables'] := ['s','t'];
  prb['parameters'] := ['x','y','z'];
  eval(prb);
end proc: