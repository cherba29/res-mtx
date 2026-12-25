# Side Bisector Relation
SideBisector := proc()
local prb, b,c,ai,ae,be,a;

  prb[polynomials] := [
    ai^2*(b+c)^2 - c*b*(c+b-a)*(c+b+a),
    ae^2*(c-b)^2 - c*b*(a+b-c)*(c-b+a),
    be^2*(c-a)^2 - a*c*(a+b-c)*(c+b-a)
  ];
  prb['variables'] := ['b', 'c'];
  prb['parameters'] := ['ai','ae', 'be', 'a'];
  prb['nickname'] := "SideBisector";
  prb['pname'] := "Side Bisector";
  prb['desc'] := "Side Bisector problem from Saxena's thesis";
  eval(prb);
end proc: