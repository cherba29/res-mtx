_Program_['name'] := "Problem2DixonMatrix";
_Program_['description'] := "Creates Dixon Matrix given a polynomial system ";
_Program_['version'] := "0.100";
_Program_['runby'] := "Maple 11.00, IBM INTEL NT, Feb 16 2007 Build ID 277223";
_Program_['runon'] := "IBM INTEL NT";
_Program_['rundate'] := "2026-12-25 13:26:34";
_Program_['timitlimit'] := "120.000";
#------------------------------------------
# Input file for MatDetIntterp Interpolator.

# Dixon Matrix for Polynomial System "Equilibrium of a Lorentz system"
_Problem_Info_['name'] := "Equilibrium of a Lorentz system";
_Problem_Info_['desc'] := "Equilibrium of a Lorentz system";
_Problem_Info_['variables'] := [x, y, z];
_Problem_Info_['parameters'] := [a, t];
# Polynomial system of 4 polynomials in 3 variables.
_Problem_Info_['polynomials'] := [
  y*(z-t)-x-a, # Total Degree: 1
  z*(t-x)-y+a, # Total Degree: 2
  t*(x-y)-z+a, # Total Degree: 1
  x*(y-z)-t+a # Total Degree: 2
];
_Problem_Info_['ProjectiveBounds'] := [4, 2, 4, 2]; # Total of 12
# -----------------------------------------

# List of 2 variable(s) appearing in the matrix.
Variables := ['a','t'];


_Problem_Info_['matrixtype'] := "Dixon";
_Problem_Info_['mtxRowH'] := [1, x_, y_, x_^2, x_*y_];
_Problem_Info_['mtxColH'] := [y*z, z^2, y, z, 1];
_Matrix_['totalTime'] := 0.015;
_Matrix_['density'] := 96.000;

Elimination['matrix']:=array(`sparse`, 1..5,1..5,[
(1,1)=-a*(t+1),
(1,2)=t*(1+a),
(1,3)=a*(1+2*t^2+t),
(1,4)=-a-t^2-t^3-t^2*a,
(1,5)=(t^3+t^2+1)*(t-a),
(2,1)=a-t^2,
(2,2)=t^2,
(2,3)=1+t^2+t^3-2*t*a,
(2,4)=-1-a-t^3,
(2,5)=-t*(t-t*a+2*a+t^2),
(3,1)=1+t^2,
(3,2)=-1-t^2,
(3,3)=a*(t-1),
(3,4)=a-t^2,
(3,5)=-t*(t-a),
(4,1)=t,
(4,3)=-t*(t+1),
(4,4)=-1,
(4,5)=-a*(t-1),
(5,1)=-t,
(5,2)=-1,
(5,3)=-t,
(5,4)=t^2+a,
(5,5)=t*a]
); # 5x5 matrix is 96.000% dense

# Interpolate following expression
Interpolate:=Det(Elimination);
Status := 'SUCCESS';
