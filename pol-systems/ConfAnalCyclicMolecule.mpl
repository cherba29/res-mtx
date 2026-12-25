#--------------------------------------------------------------------- 
## Conformal Analysis of Cyclic Molecules 
#     Eliminate t1,t2,t3 from q1,q2,q3. Dixon: 8 X 8.
ConfAnalCyclicMolecule := proc()
local prb, B11,B12,B13,B14,B15,B21,B22,B23,B24,B25,
  B31,B32,B33,B34,B35, t1,t2,t3,u0,u1,u2,u3;
  B11 := -13; B12 := -1; B13 := -1; B14 := -1; B15 := 24;
  B21 := -13; B22 := -1; B23 := -1; B24 := -1; B25 := 24;
  B31 := -13; B32 := -1; B33 := -1; B34 := -1; B35 := 24;
  prb['polynomials'] := [
    B11 + B12*t2^2 + B13*t3^2 + B14*t2^2*t3^2 + B15*t2*t3,
    B21 + B22*t3^2 + B23*t1^2 + B24*t3^2*t1^2 + B25*t3*t1,
    B31 + B32*t1^2 + B33*t2^2 + B34*t1^2*t2^2 + B35*t1*t2,
    u0+u1*t1+u2*t2+u3*t3
  ];
  prb['variables'] := [t1,t2,t3];
  prb['parameters'] := [u0,u1,u2,u3];
  prb['nickname'] := "ConfAnalCyclicMoleculeSU";
  prb['pname'] := "Conformal Analysis of Cyclic Molecules specialized U-res";
  prb['desc'] := "Conformal Analysis of Cyclic Molecules spacialized U-res";
  eval(prb);
end proc:

ConfAnalCyclicMoleculeHidden := proc()
local prb, B11,B12,B13,B14,B15,B21,B22,B23,B24,B25,
  B31,B32,B33,B34,B35, t1,t2,t3,u0,u1,u2,u3;
  B11 := -13; B12 := -1; B13 := -1; B14 := -1; B15 := 24;
  B21 := -13; B22 := -1; B23 := -1; B24 := -1; B25 := 24;
  B31 := -13; B32 := -1; B33 := -1; B34 := -1; B35 := 24;
  prb['polynomials'] := [
    B11 + B12*t2^2 + B13*t3^2 + B14*t2^2*t3^2 + B15*t2*t3,
    B21 + B22*t3^2 + B23*t1^2 + B24*t3^2*t1^2 + B25*t3*t1,
    B31 + B32*t1^2 + B33*t2^2 + B34*t1^2*t2^2 + B35*t1*t2
  ];
  prb['variables'] := [t1,t2];
  prb['parameters'] := [t3];
  prb['nickname'] := "ConfAnalCyclicMoleculeSH";
  prb['pname'] := "Conformal Analysis of Cyclic Molecules";
  prb['desc'] := "Conformal Analysis of Cyclic Molecules spacialized hidden";
  eval(prb);
end proc:

#--------------------------------------------------------------------
ConfAnalCyclicMoleculeGeneric := proc()
local prb, B11,B12,B13,B14,B15,B21,B22,B23,B24,B25,
  B31,B32,B33,B34,B35, t1,t2,t3,u0,u1,u2,u3;
  prb['polynomials'] := [
    B11 + B12*t2^2 + B13*t3^2 + B14*t2^2*t3^2 + B15*t2*t3,
    B21 + B22*t3^2 + B23*t1^2 + B24*t3^2*t1^2 + B25*t3*t1,
    B31 + B32*t1^2 + B33*t2^2 + B34*t1^2*t2^2 + B35*t1*t2,
    u0+u1*t1+u2*t2+u3*t3
  ];
  prb['variables'] := ['t1','t2','t3'];
  prb['parameters'] := ['u0','u1','u2','u3','B11','B12','B13','B14','B15','B21','B22','B23','B24','B25',
  'B31','B32','B33','B34','B35'];
  prb['nickname'] := "ConfAnalCyclicMoleculeGU";
  prb['pname'] := "Conformal Analysis of Cyclic Molecules";
  prb['desc'] := "Conformal Analysis of Cyclic Molecules generic U-Res";  
  eval(prb);
end proc:

#--------------------------------------------------------------------
ConfAnalCyclicMoleculeGenericHidden := proc()
local prb, B11,B12,B13,B14,B15,B21,B22,B23,B24,B25,
  B31,B32,B33,B34,B35, t1,t2,t3,u0,u1,u2,u3;
  prb['polynomials'] := [
    B11 + B12*t2^2 + B13*t3^2 + B14*t2^2*t3^2 + B15*t2*t3,
    B21 + B22*t3^2 + B23*t1^2 + B24*t3^2*t1^2 + B25*t3*t1,
    B31 + B32*t1^2 + B33*t2^2 + B34*t1^2*t2^2 + B35*t1*t2
  ];
  prb['variables'] := ['t1','t2'];
  prb['parameters'] := ['t3','B11','B12','B13','B14','B15','B21','B22','B23','B24','B25',
  'B31','B32','B33','B34','B35'];
  prb['nickname'] := "ConfAnalCyclicMoleculeGH";
  prb['pname'] := "Conformal Analysis of Cyclic Molecules";
  prb['desc'] := "Conformal Analysis of Cyclic Molecules generic hidden";  
  eval(prb);
end proc: