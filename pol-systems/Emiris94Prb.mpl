# This small example problem appears in Emiris thesis 1994
# as an example for construction Newton matrices
EmirisProblem := proc()
local prb;
  prb['pname'] := "Emirs94exp";
  prb['nickname'] := "Emirs94exp";
  prb['desc'] := "A generic example problem which appeared in Emiris Thesis 1994";
  prb['polynomials'] := [
    a21*x^2*y + a11*x*y + a10*x + a00,
    b22*x^2*y^2 + b21*x^2*y  + b10*x + b01*y,
    c11*x*y + c10*x + c01*y + c00
  ];
  prb['variables'] := [x, y];
  prb['parameters'] := ['a21', 'a10', 'a11', 'a00', 
                        'b22', 'b21', 'b10', 'b01',
                        'c11', 'c10', 'c01', 'c00'];
  eval(prb);                         
end: