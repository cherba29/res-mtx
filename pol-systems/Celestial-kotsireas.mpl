N:=start;

printf("+-----+-----+------+--------------+--------------------+------------------------------------------+");print();
printf("|  No |  d  | #par |   Filename   | Name               |  Description                             |");print();
printf("+-----+-----+------+--------------+--------------------+------------------------------------------+");print();

#========================================================
problem[N]['polynomials'] := [
1 + f^2 + s^4 - 4*p*s^2 - 2*s^2 + 4*p,
f^3*s^5 + 4*f^3*s*p^2 - 5*f^3*s^3*p + s^3*m*f^3 + 3*f^3*p*s - s^2*f^3 - 3*s*m*f^3*p + 2*p^3 - 2*p^3*m*f^3,
- s^4*f^3 + 3*s^2*p*f^3 + s^2*m*f^3 + f^3*s^2 + 2*p^3*s - p*f^3 - f^3*m*p
];
problem[N]['variables'] := [s,p];
problem[N]['parameters'] := [f, m];
problem[N]['pname'] := "Celestial3-final";
problem[N]['desc'] := "Celestial 3-body problem by Kotsireas";
problem[N]['file'] := cat("celestial",N);
printf(`| %3d | %3d | %4d | %-12s | %-18s | %-40s |`,
  N, nops(problem[N]['variables']), nops(problem[N]['parameters']),
  problem[N]['file'], problem[N]['pname'], problem[N]['desc']);print();
N := N + 1;
#========================================================
problem[N]['polynomials'] := [
(b^2-d^2)^2 - 2*b^2 - 2*d^2 + f^2 + 1,
f^3*(d^5 + b^5 - d^3*b^2 - d^2*b^3 - d^3 - b^3 + m*d^3 + m*b^3-2*m*d^3*b^3) + 2*b^3*d^3,
f^3*(-b^4-d*b^3 + m*b^2 + b^2 - b*d^3 + m*b*d + b*d - d^4 + m*d^2 + d^2)+ 2*d^3*b^3*(b + d)
];
problem[N]['variables'] := [b,d];
problem[N]['parameters'] := [m,f];
problem[N]['pname'] := "Celestial3-prefinal";
problem[N]['desc'] := "Celestial 3-body problem by Kotsireas";
problem[N]['file'] := cat("celestial",N);
printf(`| %3d | %3d | %4d | %-12s | %-18s | %-40s |`,
  N, nops(problem[N]['variables']), nops(problem[N]['parameters']),
  problem[N]['file'], problem[N]['pname'], problem[N]['desc']);print();
N := N + 1;

#========================================================

printf("+-----+-----+------+--------------+--------------------+------------------------------------------+");print();

start:=N;
