#--------------------------------------------------------------------- 
# 12. Implicitization of bicubic suface.  
#    Eliminate s,t 
ImplicitBicubic := proc()
local prb, x, y, z, s, t;
  prb['pname'] := "Implicitization of Bicubic";
  prb['nickname'] := "ImplicitBiCubic";
  prb['desc'] := "Implicitization of Bicubic surface";
  prb['polynomials'] := [
    x-3*t*(t-1)^2-(s-1)^3-3*s,
    y-3*s*(s-1)^2-t^3-3*t,
    z+3*s*(s^2-5*s+5)*t^3+3*(s^3+6*s^2-9*s+1)*t^2-t*(6*s^3+9*s^2-18*s+3)+3*s*(s-1) 
  ]; 
  prb['variables'] := [s,t]; 
  prb['parameters'] := [x,y,z]; 
  eval(prb);
end proc: