
function [ M ] = diff_V1V2V2_V2_3D_submit(v1, v2)

%% The complete functions 

v11 = v1(1); 
v12 = v1(2); 
v13 = v1(3);

v21 = v2(1);
v22 = v2(2); 
v23 = v2(3);

% Jacobian function
Jac_11 = 2 * v11 * v21 + v12 * v22 + v13 * v23;
Jac_12 = v12 * v21; 
Jac_13 = v13 * v21; 

Jac_21 = v11 * v22; 
Jac_22 = v11 * v21 + 2 * v12 * v22 + v13 * v23;
Jac_23 = v13 * v22;

Jac_31 = v11 * v23; 
Jac_32 = v12 * v23; 
Jac_33 = v11 * v21 + v12 * v22 + 2 * v13 * v23;

% The Jacobian output  
M = [Jac_11, Jac_12, Jac_13;
     Jac_21, Jac_22, Jac_23;
     Jac_31, Jac_32, Jac_33];

end

