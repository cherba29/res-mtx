#--------------------------------------------------------------------- 
# Distantce of intersection of two conics from the origin 

DistXConicOprb:=proc()
local prb, x, y, a1,a2,b1,b2,c1,c2,d1,d2,e1,e2,f1,f2,T;
  prb['nickname'] := "DistXConicO";
  prb['pname'] := "Distantce of intersection of two conics from the origin";
  prb['desc'] := "Distantce of intersection of two conics from the origin";
  prb['polynomials'] := [
   	a1*x^2 + b1*x*y + c1*y^2 + d1*x + e1*y + f1,
 	a2*x^2 + b2*x*y + c2*y^2 + d2*x + e2*y + f2,
 	x^2 + y^2 - T 
  ]; 
  prb['variables'] := ['x','y']; 
  prb['parameters'] := ['a1','a2','b1','b2','c1','c2','d1','d2','e1','e2','f1','f2','T']; 
  eval(prb);
end proc: