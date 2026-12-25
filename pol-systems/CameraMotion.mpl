#--------------------------------------------------------------------- 
# 16. Camera Motion from point matches 
#     Eliminate q1,q2,q3,d2,d3 
CameraMotion := proc()
local die, a1, a2, a3, a4, a5, a1p, a2p, a3p, a4p, a5p, q, d, prb,
      q1,q2,q3,d2,d3, d1;
  
  die := rand(1..99);

  a1 := vector([die(),die(),die()]);
  a2 := vector([die(),die(),die()]);
  a3 := vector([die(),die(),die()]);
  a4 := vector([die(),die(),die()]);
  a5 := vector([die(),die(),die()]);
  a1p := vector([die(),die(),die()]);
  a2p := vector([die(),die(),die()]);
  a3p := vector([die(),die(),die()]);
  a4p := vector([die(),die(),die()]);
  a5p := vector([die(),die(),die()]);

  q := vector([q1,q2,q3]);

  d := vector([d1,d2,d3]);

  prb['nickname'] := "CameraMotion";
  prb['pname'] := "Camera Motion from point matches";
  prb['desc'] := "Camera Motion from point matches";
  prb['polynomials'] := [ 
      (linalg[multiply](linalg[transpose](a1),q))*(linalg[multiply](linalg[transpose](d),a1p))
      + linalg[multiply](linalg[transpose](a1),a1p)
      + linalg[multiply](linalg[transpose](linalg[crossprod](a1,q)),a1p)
      + linalg[multiply](linalg[transpose](linalg[crossprod](a1,q)),linalg[crossprod](d,a1p))
      + linalg[multiply](linalg[transpose](a1),linalg[crossprod](d,a1)),
     
      (linalg[multiply](linalg[transpose](a2),q))*(linalg[multiply](linalg[transpose](d),a2p))
      + linalg[multiply](linalg[transpose](a2),a2p)
      + linalg[multiply](linalg[transpose](linalg[crossprod](a2,q)),a2p)
      + linalg[multiply](linalg[transpose](linalg[crossprod](a2,q)),linalg[crossprod](d,a2p))
      + linalg[multiply](linalg[transpose](a2),linalg[crossprod](d,a2)),

      (linalg[multiply](linalg[transpose](a3),q))*(linalg[multiply](linalg[transpose](d),a3p))
      + linalg[multiply](linalg[transpose](a3),a3p)
      + linalg[multiply](linalg[transpose](linalg[crossprod](a3,q)),a3p)
      + linalg[multiply](linalg[transpose](linalg[crossprod](a3,q)),linalg[crossprod](d,a3p))
      + linalg[multiply](linalg[transpose](a3),linalg[crossprod](d,a3)),

      (linalg[multiply](linalg[transpose](a4),q))*(linalg[multiply](linalg[transpose](d),a4p))
      + linalg[multiply](linalg[transpose](a4),a4p)
      + linalg[multiply](linalg[transpose](linalg[crossprod](a4,q)),a4p)
      + linalg[multiply](linalg[transpose](linalg[crossprod](a4,q)),linalg[crossprod](d,a4p))
      + linalg[multiply](linalg[transpose](a4),linalg[crossprod](d,a4)),

      (linalg[multiply](linalg[transpose](a5),q))*(linalg[multiply](linalg[transpose](d),a5p))
      + linalg[multiply](linalg[transpose](a5),a5p)
      + linalg[multiply](linalg[transpose](linalg[crossprod](a5,q)),a5p)
      + linalg[multiply](linalg[transpose](linalg[crossprod](a5,q)),linalg[crossprod](d,a5p))
      + linalg[multiply](linalg[transpose](a5),linalg[crossprod](d,a5)),

      1 - linalg[multiply](linalg[transpose](d),q)
  ];
  prb['variables'] := [q1,q2,q3,d2,d3];
  prb['parameters'] := [d1];
  eval(prb);
end proc: