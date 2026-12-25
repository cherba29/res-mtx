#--------------------------------------------------------------------- 
## Conditions for perpendicular intersection of conic and a circle 
#    Eliminate x,y 
CondPerpendXConicCircle:=proc()
local q41, q42, prb, a, b, c, d, e, f, d1,e1,f1,x,y;
  q41 := a*x^2 + b*x*y + c*y^2 + d*x + e*y + f;
  q42 := x^2 + y^2 + d1*x + e1*y + f1;  
  prb['polynomials'] := [   	
    q41, 	
    q42, 	
    diff(q41,x)*diff(q42,x)+diff(q41,y)*diff(q42,y) 
  ];
  prb['variables'] := ['x','y']; 
  prb['parameters'] := ['a','b','c','d','e','f','d1','e1','f1'];
  prb['desc'] := "Conditions for perpendicular intersection of conic and a circle";
  prb['pname'] := "CondPerpendXConicCircle";
  prb['nickname'] := "CondPerpendXConicCircle";
  eval(prb);
end proc: