
function [pts_measure, z_mesh] = get_interpmesh_v2_submit( para_input )

    % initialization settings
    x_min = para_input.x_min; 
    x_max = para_input.x_max; 
    y_min = para_input.y_min; 
    y_max = para_input.y_max;
    Npts_x = para_input.Npts_x;
    Npts_y = para_input.Npts_y;
    pts_base = para_input.pts_base; 
    flag_method = para_input.flag_method; 

    % interpolation shape
    x_list = x_min : ((x_max - x_min) ./ Npts_x ) : x_max;
    y_list = y_min : ((y_max - y_min) ./ Npts_y ) : y_max;
    x_pts = pts_base(:,1);
    y_pts = pts_base(:,2); 
    z_pts = pts_base(:,3); 
   
    % ordered interpolation mesh 
    [X_mesh, Y_mesh] = meshgrid(x_list, y_list);
    z_mesh = griddata(x_pts, y_pts, z_pts, X_mesh, Y_mesh, flag_method); 
    z_mesh(isnan(z_mesh)) = mean(z_pts);
    
    % Reorder the list
    x_mesh_use = []; 
    y_mesh_use = [];
    z_mesh_use = []; 
    for i = 1 : size(z_mesh, 1)
       if rem(i,2) == 0
           x_mesh_list = X_mesh(i,:); 
           y_mesh_list = Y_mesh(i,:); 
           z_mesh_list = z_mesh(i,:); 
       end
       if rem(i,2) ~= 0
          x_mesh_list = flip(X_mesh(i,:));
          y_mesh_list = flip(Y_mesh(i,:));
          z_mesh_list = flip(z_mesh(i,:));
       end
       x_mesh_use = [x_mesh_use,x_mesh_list];
       y_mesh_use = [y_mesh_use,y_mesh_list]; 
       z_mesh_use = [z_mesh_use,z_mesh_list]; 
    end

    x_measure = x_mesh_use(:);
    y_measure = y_mesh_use(:);
    z_measure = z_mesh_use(:);
    pts_measure = [x_measure, y_measure, z_measure];
  
end 

