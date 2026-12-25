# Invariant Relation Kapur, Saxena
InvariantRelation:=proc()
local prb, a1,a2,b1,b2,P1,P2,P3,Q1,Q2,c1,c2,c3,l1,l2;

  prb[polynomials] := [
    P1-c1*b2^2 + 2*c2*b2*b1 - c3*b1^2,
    P2-c2*b2*a1 + c3*b1*a1 + c1*b2*a2 - c2*a2*b1,
    P3-c3*a1^2-c1*a2^2+2*c2*a2*a1,
    Q1+l1*b2-l2*b1,
    Q2-l1*a2+l2*a1
  ];
  prb['variables'] := ['a1', 'a2', 'b1', 'b2'];
  prb['parameters'] := [
    'P1','P2','P3','Q1','Q2', 
    'c1','c2','c3','l1','l2'];
  eval(prb);
end proc:
 