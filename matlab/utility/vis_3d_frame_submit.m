

function [ tform_config_input_in_world ] = vis_3d_frame_submit( tform_input_in_world )

    pts_org_homogenous_ref = [0.0, 0.0, 0.0, 1.0];
    pts_x_homogenous_ref =   [1.0, 0.0, 0.0, 1.0]; 
    pts_y_homogenous_ref =   [0.0, 1.0, 0.0, 1.0];
    pts_z_homogenous_ref =   [0.0, 0.0, 1.0, 1.0];
    
    pts_org_input_in_world = ( tform_input_in_world * pts_org_homogenous_ref' )';

    pts_x_input_in_world = ( tform_input_in_world * pts_x_homogenous_ref' )'; 
    pts_y_input_in_world = ( tform_input_in_world * pts_y_homogenous_ref' )'; 
    pts_z_input_in_world = ( tform_input_in_world * pts_z_homogenous_ref' )'; 
    
    vec_x_input_in_world = [pts_x_input_in_world - pts_org_input_in_world]; 
    vec_y_input_in_world = [pts_y_input_in_world - pts_org_input_in_world]; 
    vec_z_input_in_world = [pts_z_input_in_world - pts_org_input_in_world]; 

    tform_config_input_in_world = [];
    tform_config_input_in_world.pts_org_input_in_world = pts_org_input_in_world; 

    tform_config_input_in_world.pts_x_input_in_world = pts_x_input_in_world; 
    tform_config_input_in_world.pts_y_input_in_world = pts_y_input_in_world; 
    tform_config_input_in_world.pts_z_input_in_world = pts_z_input_in_world; 

    tform_config_input_in_world.vec_x_input_in_world = vec_x_input_in_world; 
    tform_config_input_in_world.vec_y_input_in_world = vec_y_input_in_world; 
    tform_config_input_in_world.vec_z_input_in_world = vec_z_input_in_world; 

end 