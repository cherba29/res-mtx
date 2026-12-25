#--------------------------------------------------------------------- 
# 13. Implitization of dense bicubic surface parametrization 
#     Eliminate s,t 
ImplicitDenseBicubic := proc()
local prb, s, t, x, y, z;
  prb['polynomials'] := [
  	t^3*(-85*s^3-55*s^2-37*s-35)+t^2*(97*s^3+50*s^2+79*s+56)
      +t*(49*s^3+63*s^2+57*s-59)+45*s^3-8*s^2-93*s+92
      -x*(t^3*(-53*s^3+85*s^2+49*s+78)+t^2(17*s^3+72*s^2-99*s-85)
      +t*(-86*s^3+30*s^2+80*s+72)+66*s^3-29*s^2-91*s-53),

  	t^3*(43*s^3-62*s^2+77*s+66)+t^2*(54*s^3-5*s^2+99*s-61)
      +t*(-50*s^3-12*s^2-18*s+31)-26*s^3-62*s^2+s-47
      -y*(t^3*(-53*s^3+85*s^2+49*s+78)+t^2(17*s^3+72*s^2-99*s-85)
      +t*(-86*s^3+30*s^2+80*s+72)+66*s^3-29*s^2-91*s-53),

  	t^3*(-91*s^3-47*s^2-61*s+41)+t^2*(-58*s^3-90*s^2+53*s-1)
      +t*(94*s^3+83*s^2-86*s+23)-84*s^3+19*s^2-50*s+88
      -z*(t^3*(-53*s^3+85*s^2+49*s+78)+t^2(17*s^3+72*s^2-99*s-85)
      +t*(-86*s^3+30*s^2+80*s+72)+66*s^3-29*s^2-91*s-53) 
  ]; 
  prb['variables'] := ['s','t']; 
  prb['parameters'] := ['x','y','z']; 
  prb['desc'] := "Implitization of dense bicubic surface parametrization";
  prb['nickname'] := "ImplicitDenseBicubic";
  prb['pname'] := "Implicit of Dense Bicubic";
  eval(prb);
end proc: