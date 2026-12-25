#---------------------------------------------------------------------
# Stewarts Platform problem

StewartPlatform := module()

export Hiddenq1;

local qprod, qconj;

  qprod := proc(qv1,qv2)
    local q1vect, q2vect, res1,res2,res3,res4,res5,res;

	q1vect := convert([op(2..4,qv1)],vector);
	q2vect := convert([op(2..4,qv2)],vector);

	res1 := qv1[1]*qv2[1] - multiply(transpose(q1vect),q2vect);

	res2 := vector(3);
	res2[1] := q2vect[1]*qv1[1];
	res2[2] := q2vect[2]*qv1[1];
	res2[3] := q2vect[3]*qv1[1];
	res3 := vector(3);
	res3[1] := q1vect[1]*qv2[1];
	res3[2] := q1vect[2]*qv2[1];
	res3[3] := q1vect[3]*qv2[1];

	res4 := crossprod(q1vect,q2vect);

	res5 := evalm(res2&+res3&+res4);

	res := [res1, op(convert(res5,list))];

  end;

  qconj := proc(q)	[q[1],-q[2],-q[3],-q[4]]; end:
  
  #---------------------------------------------------
  Hiddenq1 := proc()
    local prb, xd, qd, die, 
    b2d, a2d, b3d, a3d,b4d,a4d,b5d, a5d,b6d,a6d,al1,al2,al3,al4,al5,al6,
    x0,x1,x2,x3, q1,q2,q3;

    xd := [x0,x1,x2,x3]:
    qd := [1,q1,q2,q3]:

    die := rand(1..99);

    b2d := [die(),die(),die(),die()];
    a2d := [die(),die(),die(),die()];
    b3d := [die(),die(),die(),die()];
    a3d := [die(),die(),die(),die()];
    b4d := [die(),die(),die(),die()];
    a4d := [die(),die(),die(),die()];
    b5d := [die(),die(),die(),die()];
    a5d := [die(),die(),die(),die()];
    b6d := [die(),die(),die(),die()];
    a6d := [die(),die(),die(),die()];

    al1 := die();
    al2 := die();
    al3 := die();
    al4 := die();
    al5 := die();
    al6 := die();

    prb['polynomials'] := [ 
	expand(multiply(transpose(xd),xd) - al1*(multiply(transpose(qd),qd))),

	expand(multiply(transpose(b2d),qprod(xd,qd))
      -   multiply(transpose(a2d),qprod(qd,xd))
      -   multiply(transpose(qprod(qd,qprod(b2d,qconj(qd)))),a2d)
      -   multiply(transpose(qd),qd)*al2),

	expand(multiply(transpose(b3d),qprod(xd,qd))
      -   multiply(transpose(a3d),qprod(qd,xd))
      -   multiply(transpose(qprod(qd,qprod(b3d,qconj(qd)))),a3d)
      -   multiply(transpose(qd),qd)*al3),

	expand(multiply(transpose(b4d),qprod(xd,qd))
      -   multiply(transpose(a4d),qprod(qd,xd))
      -   multiply(transpose(qprod(qd,qprod(b4d,qconj(qd)))),a4d)
      -   multiply(transpose(qd),qd)*al4),

	expand(multiply(transpose(b5d),qprod(xd,qd))
      -   multiply(transpose(a5d),qprod(qd,xd))
      -   multiply(transpose(qprod(qd,qprod(b5d,qconj(qd)))),a5d)
      -   multiply(transpose(qd),qd)*al5),
	
	expand(multiply(transpose(b6d),qprod(xd,qd))
      -   multiply(transpose(a6d),qprod(qd,xd))
      -   multiply(transpose(qprod(qd,qprod(b6d,qconj(qd)))),a6d)
      -   multiply(transpose(qd),qd)*al6),

	expand(multiply(transpose(xd),qconj(qd)))
    ];
    prb['variables'] := [x0,x1,x2,x3,q2,q3];
    prb['parameters'] := [q1];
  end proc:

  #---------------------------------------------------------------------
  HiddenX3 := proc()
    local prb, x0,x1,x2,x3, q1,q2,q3,
    b2d, a2d, b3d, a3d,b4d,a4d,b5d, a5d,b6d,a6d,al1,al2,al3,al4,al5,al6,
    xd,qd,die;
    
    xd := [x0,x1,x2,x3]:
    qd := [1,q1,q2,q3]:

    die := rand(1..99);

    b2d := [die(),die(),die(),die()];
    a2d := [die(),die(),die(),die()];
    b3d := [die(),die(),die(),die()];
    a3d := [die(),die(),die(),die()];
    b4d := [die(),die(),die(),die()];
    a4d := [die(),die(),die(),die()];
    b5d := [die(),die(),die(),die()];
    a5d := [die(),die(),die(),die()];
    b6d := [die(),die(),die(),die()];
    a6d := [die(),die(),die(),die()];

    al1 := die();
    al2 := die();
    al3 := die();
    al4 := die();
    al5 := die();
    al6 := die();
    
    
    prb['polynomials'] := [ 
	expand(multiply(transpose(xd),xd) - al1*(multiply(transpose(qd),qd))),

	expand(multiply(transpose(b2d),qprod(xd,qd))
      -   multiply(transpose(a2d),qprod(qd,xd))
      -   multiply(transpose(qprod(qd,qprod(b2d,qconj(qd)))),a2d)
      -   multiply(transpose(qd),qd)*al2),

	expand(multiply(transpose(b3d),qprod(xd,qd))
      -   multiply(transpose(a3d),qprod(qd,xd))
      -   multiply(transpose(qprod(qd,qprod(b3d,qconj(qd)))),a3d)
      -   multiply(transpose(qd),qd)*al3),

	expand(multiply(transpose(b4d),qprod(xd,qd))
      -   multiply(transpose(a4d),qprod(qd,xd))
      -   multiply(transpose(qprod(qd,qprod(b4d,qconj(qd)))),a4d)
      -   multiply(transpose(qd),qd)*al4),

	expand(multiply(transpose(b5d),qprod(xd,qd))
      -   multiply(transpose(a5d),qprod(qd,xd))
      -   multiply(transpose(qprod(qd,qprod(b5d,qconj(qd)))),a5d)
      -   multiply(transpose(qd),qd)*al5),
	
	expand(multiply(transpose(b6d),qprod(xd,qd))
      -   multiply(transpose(a6d),qprod(qd,xd))
      -   multiply(transpose(qprod(qd,qprod(b6d,qconj(qd)))),a6d)
      -   multiply(transpose(qd),qd)*al6),

	expand(multiply(transpose(xd),qconj(qd)))
    ];
    prb['variables'] := ['x0','x1','x2','q1','q2','q3'];
    prb['parameters'] := ['x3'];
    eval(prb);
  end proc:
end module:


