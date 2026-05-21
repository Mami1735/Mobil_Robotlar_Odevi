import numpy as np
import matplotlib.pyplot as plt
import math


DT = 0.1  
SIM_TIME = 200.0  

START = np.array([30.0, 10.0])
GOAL = np.array([150.0, 25.0])


NUM_OBSTACLES = 20        
MIN_W, MAX_W = 4.0, 10.0  
MIN_H, MAX_H = 3.0, 8.0   
MARGIN = 12.0             

np.random.seed(42)  

def check_rect_overlap(c1, c2, padding=2.5):
    cx1, cy1, w1, h1 = c1
    cx2, cy2, w2, h2 = c2
    return abs(cx1 - cx2) < (w1 + w2) / 2.0 + padding and \
           abs(cy1 - cy2) < (h1 + h2) / 2.0 + padding


OBSTACLES = [
    ('rectangle', (40.0, 40.0, 8.0, 8.0)),
    ('rectangle', (70.0, 35.0, 8.0, 8.0)),
    ('rectangle', (100.0, 30.0, 4.0, 4.0))
]
attempts = 0
while len(OBSTACLES) < NUM_OBSTACLES and attempts < 5000:
    attempts += 1
    cx = np.random.uniform(10.0, 150.0)
    cy = np.random.uniform(5.0, 55.0)
    w  = np.random.uniform(MIN_W, MAX_W)
    h  = np.random.uniform(MIN_H, MAX_H)

    
    if math.hypot(cx - START[0], cy - START[1]) < MARGIN:
        continue
    if math.hypot(cx - GOAL[0],  cy - GOAL[1])  < MARGIN:
        continue

    
    overlap = False
    for existing in OBSTACLES:
        if check_rect_overlap((cx, cy, w, h), existing[1]):
            overlap = True
            break
    if overlap:
        continue

    OBSTACLES.append(('rectangle', (cx, cy, w, h)))


NOISE_V     = 0.1                  
NOISE_W     = np.deg2rad(5.0)      
NOISE_LIDAR = 0.5                  


Q = np.diag([NOISE_V**2, NOISE_W**2])          
R = np.diag([NOISE_LIDAR**2, NOISE_LIDAR**2])   


K_ATT     = 1.2 
K_REP     = 200
D_OBS     = 10 
LIDAR_RANGE = 30.0 



def pi_2_pi(angle):
    
    return (angle + math.pi) % (2 * math.pi) - math.pi


def get_distance_and_vector(rx, ry, obstacle):
    
    obs_type, params = obstacle
    cx, cy, w, h = params

    x_min, x_max = cx - w / 2, cx + w / 2
    y_min, y_max = cy - h / 2, cy + h / 2

    
    px = max(x_min, min(rx, x_max))
    py = max(y_min, min(ry, y_max))

    dx = rx - px
    dy = ry - py
    dist = math.hypot(dx, dy)

    if dist < 1e-5:
        
        dx_c = rx - cx
        dy_c = ry - cy
        dist_c = math.hypot(dx_c, dy_c)
        if dist_c > 0:
            return 0.0, np.array([dx_c / dist_c, dy_c / dist_c])
        return 0.0, np.array([1.0, 0.0])

    return dist, np.array([dx / dist, dy / dist])


def get_ray_intersection(rx, ry, angle, obstacle):
    obs_type, params = obstacle
    cx, cy, w, h = params
    x_min, x_max = cx - w / 2, cx + w / 2
    y_min, y_max = cy - h / 2, cy + h / 2
    
    t_min = float('inf')
    intersect_x, intersect_y = None, None
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)

    if abs(cos_a) > 1e-6:
        t1 = (x_min - rx) / cos_a
        if t1 > 0:
            y = ry + t1 * sin_a
            if y_min <= y <= y_max and t1 < t_min:
                t_min, intersect_x, intersect_y = t1, x_min, y
        t2 = (x_max - rx) / cos_a
        if t2 > 0:
            y = ry + t2 * sin_a
            if y_min <= y <= y_max and t2 < t_min:
                t_min, intersect_x, intersect_y = t2, x_max, y

    if abs(sin_a) > 1e-6:
        t3 = (y_min - ry) / sin_a
        if t3 > 0:
            x = rx + t3 * cos_a
            if x_min <= x <= x_max and t3 < t_min:
                t_min, intersect_x, intersect_y = t3, x, y_min
        t4 = (y_max - ry) / sin_a
        if t4 > 0:
            x = rx + t4 * cos_a
            if x_min <= x <= x_max and t4 < t_min:
                t_min, intersect_x, intersect_y = t4, x, y_max

    return t_min, intersect_x, intersect_y


def simulate_lidar_point_cloud(rx, ry, ryaw, obstacles, num_rays=180, max_range=30.0, noise_std=0.1):
    point_cloud = []
    angles = np.linspace(0, 2*math.pi, num_rays, endpoint=False)
    for angle in angles:
        ray_angle = ryaw + angle
        min_dist = float('inf')
        closest_pt = None
        for obs in obstacles:
            dist, ix, iy = get_ray_intersection(rx, ry, ray_angle, obs)
            if dist < min_dist:
                min_dist = dist
                closest_pt = (ix, iy)
        if closest_pt is not None and min_dist <= max_range:
            noisy_dist = min_dist + np.random.randn() * noise_std
            if noisy_dist > 0:
                px = rx + noisy_dist * math.cos(ray_angle)
                py = ry + noisy_dist * math.sin(ray_angle)
                point_cloud.append((px, py))
    return point_cloud


def cluster_lidar_points(point_cloud, dist_threshold=2.0):
    clusters = []
    if not point_cloud:
        return clusters
    current_cluster = [point_cloud[0]]
    for i in range(1, len(point_cloud)):
        p1 = point_cloud[i-1]
        p2 = point_cloud[i]
        if math.hypot(p1[0]-p2[0], p1[1]-p2[1]) < dist_threshold:
            current_cluster.append(p2)
        else:
            clusters.append(current_cluster)
            current_cluster = [p2]
    if len(clusters) > 0:
        p_first, p_last = clusters[0][0], current_cluster[-1]
        if math.hypot(p_first[0]-p_last[0], p_first[1]-p_last[1]) < dist_threshold:
            clusters[0] = current_cluster + clusters[0]
        else:
            clusters.append(current_cluster)
    else:
        clusters.append(current_cluster)
        
    cluster_centers = []
    for cluster in clusters:
        x_c = sum(p[0] for p in cluster) / len(cluster)
        y_c = sum(p[1] for p in cluster) / len(cluster)
        cluster_centers.append((x_c, y_c))
    return cluster_centers


def draw_obstacle(ax, obstacle, color='gray', alpha=0.85):
    
    _, params = obstacle
    cx, cy, w, h = params
    rect = plt.Rectangle(
        (cx - w / 2, cy - h / 2), w, h,
        facecolor=color, alpha=alpha, linewidth=1.5, edgecolor='black'
    )
    ax.add_patch(rect)


def non_holonomic_motion_model(x, u):
    
    F = np.eye(3)
    B = np.array([
        [math.cos(x[2, 0]) * DT, 0],
        [math.sin(x[2, 0]) * DT, 0],
        [0.0, DT]
    ])
    x = F @ x + B @ u
    x[2, 0] = pi_2_pi(x[2, 0])
    return x


def jacob_f(x, u):
    
    yaw = x[2, 0]
    v   = u[0, 0]
    return np.array([
        [1.0, 0.0, -DT * v * math.sin(yaw)],
        [0.0, 1.0,  DT * v * math.cos(yaw)],
        [0.0, 0.0,  1.0]
    ])


def observation_model(x):
    
    H = np.array([[1.0, 0.0, 0.0],
                  [0.0, 1.0, 0.0]])
    return H @ x


def jacob_h():
    
    return np.array([[1.0, 0.0, 0.0],
                     [0.0, 1.0, 0.0]])


def ekf_estimation(x_est, P_est, z, u):
    
    
    x_pred = non_holonomic_motion_model(x_est, u)
    jF = jacob_f(x_est, u)
    G = np.array([
        [math.cos(x_est[2, 0]) * DT, 0],
        [math.sin(x_est[2, 0]) * DT, 0],
        [0.0, DT]
    ])
    P_pred = jF @ P_est @ jF.T + G @ Q @ G.T

    jH = jacob_h()
    y  = z - observation_model(x_pred)
    S  = jH @ P_pred @ jH.T + R
    K  = P_pred @ jH.T @ np.linalg.inv(S)

    x_est = x_pred + K @ y
    P_est = (np.eye(len(x_est)) - K @ jH) @ P_pred
    return x_est, P_est


def calculate_apf_control(state, target, detected_clusters):
    
    rx, ry, ryaw = state[0, 0], state[1, 0], state[2, 0]


    dx_t = target[0] - rx
    dy_t = target[1] - ry
    dist_t = math.hypot(dx_t, dy_t)
    
    if dist_t > 0:
        att_mag = min(dist_t, 5.0) * K_ATT
        fx = att_mag * (dx_t / dist_t)
        fy = att_mag * (dy_t / dist_t)
    else:
        fx, fy = 0.0, 0.0

    
    min_dist_to_obs = float('inf')
    for cluster_center in detected_clusters:
        cx, cy = cluster_center
        dx = rx - cx
        dy = ry - cy
        dist = math.hypot(dx, dy)
        if dist < min_dist_to_obs:
            min_dist_to_obs = dist
        if dist < D_OBS and dist > 0.1:
            dir_vec = np.array([dx / dist, dy / dist])
            rep_force = K_REP * (1.0 / dist - 1.0 / D_OBS) / (dist ** 2)
            fx += rep_force * dir_vec[0]
            fy += rep_force * dir_vec[1]

    if math.hypot(fx, fy) < 0.6 and dist_t > 2.0:
        fx += 3.5 * (-dy_t / dist_t)
        fy += 3.5 * (dx_t / dist_t)

    target_yaw = math.atan2(fy, fx)
    yaw_error  = pi_2_pi(target_yaw - ryaw)

    v_cmd = np.clip(math.hypot(fx, fy), 0.0, 5.0)

    if min_dist_to_obs < 3.0:
        v_cmd *= np.clip(min_dist_to_obs / 3.0, 0.3, 1.0)

    w_cmd = np.clip(3.0 * yaw_error, -2.0, 2.0)
    return np.array([[v_cmd], [w_cmd]])



class RRTNode:
    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.parent = None


def is_in_collision(x, y, obstacle, margin=2.5):
    _, params = obstacle
    cx, cy, w, h = params
    return (cx - w/2 - margin <= x <= cx + w/2 + margin) and \
           (cy - h/2 - margin <= y <= cy + h/2 + margin)


def is_segment_in_collision(n1, n2, obstacles, margin=2.0):
    steps = 15
    for i in range(steps + 1):
        t = i / steps
        x = n1.x + t * (n2.x - n1.x)
        y = n1.y + t * (n2.y - n1.y)
        for obs in obstacles:
            if is_in_collision(x, y, obs, margin):
                return True
    return False


def plan_rrt_path(start, goal, obstacles):
    start_node = RRTNode(start[0], start[1])
    goal_node = RRTNode(goal[0], goal[1])
    tree = [start_node]
    
    np.random.seed(42)
    
    for _ in range(1500):
        if np.random.uniform(0, 1) < 0.15:
            rx, ry = goal[0], goal[1]
        else:
            rx = np.random.uniform(5.0, 155.0)
            ry = np.random.uniform(5.0, 55.0)
            
        nearest_node = min(tree, key=lambda n: math.hypot(n.x - rx, n.y - ry))
        
        angle = math.atan2(ry - nearest_node.y, rx - nearest_node.x)
        step_size = 6.0
        new_x = nearest_node.x + step_size * math.cos(angle)
        new_y = nearest_node.y + step_size * math.sin(angle)
        
        if not (0.0 <= new_x <= 160.0 and 0.0 <= new_y <= 60.0):
            continue
            
        new_node = RRTNode(new_x, new_y)
        new_node.parent = nearest_node
        
        if not is_segment_in_collision(nearest_node, new_node, obstacles):
            tree.append(new_node)
            
            if math.hypot(new_node.x - goal[0], new_node.y - goal[1]) < 8.0:
                goal_node.parent = new_node
                tree.append(goal_node)
                break
    else:
        print("RRT yol bulamadı, APF direkt hedefe yönelecek.")
        return [start, goal]
        
    path = []
    curr = goal_node
    while curr is not None:
        path.append(np.array([curr.x, curr.y]))
        curr = curr.parent
    path.reverse()
    return path



def main():
    x_true = np.array([[START[0]], [START[1]], [math.pi / 4]])
    x_est  = np.copy(x_true)
    x_dr   = np.copy(x_true)
    P_est  = np.eye(3)

    h_x_true, h_y_true   = [], []
    h_x_est,  h_y_est    = [], []
    h_x_dr,   h_y_dr     = [], []
    h_z_lidar_x, h_z_lidar_y = [], []
    h_lidar_points = []
    h_cluster_centers = []
    h_error, h_time       = [], []

    
    print("RRT Küresel Yol Planlayıcı çalıştırılıyor...")
    waypoints = plan_rrt_path(START, GOAL, OBSTACLES)
    print(f"RRT Yol Planlama Başarılı! {len(waypoints)} adet rota noktası belirlendi:")
    for idx, wp in enumerate(waypoints):
        print(f"  Nokta {idx}: [{wp[0]:.2f}, {wp[1]:.2f}]")
        
    wp_idx = 0
    time   = 0.0
    accumulated_yaw = 0.0
    prev_yaw = None

    while time <= SIM_TIME:
        time += DT

        target = waypoints[wp_idx]
        dist_to_wp = math.hypot(x_true[0, 0] - target[0], x_true[1, 0] - target[1])
        if dist_to_wp < 7.0 and wp_idx < len(waypoints) - 1:
            wp_idx += 1
            target = waypoints[wp_idx]
            print(f"-> Geçiş Noktası {wp_idx} geçildi. Yeni hedef: {target}")

       
        rx, ry, ryaw = x_true[0, 0], x_true[1, 0], x_true[2, 0]
        lidar_points = simulate_lidar_point_cloud(rx, ry, ryaw, OBSTACLES, max_range=LIDAR_RANGE, noise_std=NOISE_LIDAR)
        detected_clusters = cluster_lidar_points(lidar_points, dist_threshold=2.0)
        
        if time % 1.0 < DT: 
            h_lidar_points.extend(lidar_points)
            h_cluster_centers.extend(detected_clusters)

        u_cmd  = calculate_apf_control(x_true, target, detected_clusters)
        x_true = non_holonomic_motion_model(x_true, u_cmd)

        ud_noisy = np.array([
            [u_cmd[0, 0] + np.random.randn() * NOISE_V],
            [u_cmd[1, 0] + np.random.randn() * NOISE_W]
        ])
        z_lidar = observation_model(x_true) + np.random.randn(2, 1) * NOISE_LIDAR

        x_dr  = non_holonomic_motion_model(x_dr, ud_noisy)
        x_est, P_est = ekf_estimation(x_est, P_est, z_lidar, ud_noisy)

        error = math.hypot(x_true[0, 0] - x_est[0, 0], x_true[1, 0] - x_est[1, 0])

        h_x_true.append(x_true[0, 0]); h_y_true.append(x_true[1, 0])
        h_x_est.append(x_est[0, 0]);   h_y_est.append(x_est[1, 0])
        h_x_dr.append(x_dr[0, 0]);     h_y_dr.append(x_dr[1, 0])
        h_z_lidar_x.append(z_lidar[0, 0])
        h_z_lidar_y.append(z_lidar[1, 0])
        h_error.append(error); h_time.append(time)

       
        rx, ry, ryaw = x_true[0, 0], x_true[1, 0], x_true[2, 0]
        if math.hypot(rx - 62.0, ry - 25.0) < 5.0:
            if prev_yaw is not None:
                dyaw = pi_2_pi(ryaw - prev_yaw)
                accumulated_yaw += dyaw
            prev_yaw = ryaw
        else:
            prev_yaw = None

        dist_to_goal = math.hypot(x_true[0, 0] - GOAL[0], x_true[1, 0] - GOAL[1])
        if dist_to_goal < 2.0:
            print(f"Hedefe ulaşıldı! Süre: {time:.1f} sn")
            break


    rmse = np.sqrt(np.mean(np.square(h_error)))
    mae  = np.mean(h_error)
    print(f"Hata Analizi -> RMSE: {rmse:.4f} m, MAE: {mae:.4f} m")
    
    rotations = abs(accumulated_yaw) / (2 * math.pi)
    print(f"62,25 civarındaki kendi etrafında dönme (tam tur) sayısı: {rotations:.2f}")

    fig = plt.figure(figsize=(15, 10))

    
    ax1 = fig.add_subplot(2, 2, 1)
    for obs in OBSTACLES:
        draw_obstacle(ax1, obs)
    ax1.plot(START[0], START[1], 'go', markersize=10, label='Başlangıç')
    ax1.plot(GOAL[0],  GOAL[1],  'ro', markersize=10, label='Hedef')
    
    
    rrt_x = [wp[0] for wp in waypoints]
    rrt_y = [wp[1] for wp in waypoints]
    ax1.plot(rrt_x, rrt_y, 'g*--', alpha=0.55, label='RRT Küresel Rota')
    
    ax1.plot(h_x_true, h_y_true, 'b-',  linewidth=2, label='Gerçek Yol')
    ax1.plot(h_x_est,  h_y_est,  'r--', linewidth=2, label='EKF Tahmin Yolu')
    ax1.set_xlim(0, 160); ax1.set_ylim(0, 60)
    ax1.set_aspect('equal')
    ax1.set_title("1. Ortam Haritası ve Yol Takibi")
    ax1.set_xlabel("X (m)"); ax1.set_ylabel("Y (m)")
    ax1.legend(fontsize=7); ax1.grid(True)

   
    ax2 = fig.add_subplot(2, 2, 2)
    for obs in OBSTACLES:
        draw_obstacle(ax2, obs, alpha=0.15)
        
    if h_lidar_points:
        lx = [p[0] for p in h_lidar_points]
        ly = [p[1] for p in h_lidar_points]
        ax2.scatter(lx, ly, c='g', s=2, alpha=0.2, label='LiDAR Nokta Bulutu')
    if h_cluster_centers:
        cx = [p[0] for p in h_cluster_centers]
        cy = [p[1] for p in h_cluster_centers]
        ax2.scatter(cx, cy, c='k', marker='x', s=20, label='Algılanan Kümeler')

    ax2.scatter(h_z_lidar_x, h_z_lidar_y, c='r', s=5, alpha=0.3, label='GPS')
    ax2.plot(h_x_est, h_y_est, 'b-', linewidth=2, label='EKF Filtrelenmiş Yol')
    lidar_circle = plt.Circle(
        (h_x_est[-1], h_y_est[-1]), LIDAR_RANGE,
        color='orange', fill=False, linestyle='--', linewidth=1.5,
        label=f'LiDAR Algılama Sınırı ({LIDAR_RANGE} m)'
    )
    ax2.add_patch(lidar_circle)
    ax2.set_xlim(0, 160); ax2.set_ylim(0, 60)
    ax2.set_aspect('equal')
    ax2.set_title("2. Sensör Verisi ve Füzyon Sonucu")
    ax2.set_xlabel("X (m)"); ax2.set_ylabel("Y (m)")
    ax2.legend(fontsize=7); ax2.grid(True)

   
    ax3 = fig.add_subplot(2, 2, 3)
    ax3.plot(h_time, h_x_true, 'b-',  label='Gerçek X')
    ax3.plot(h_time, h_x_est,  'r--', label='EKF Tahmin X')
    ax3.plot(h_time, h_x_dr,   'g:',  label='DR X')
    ax3.plot(h_time, h_y_true, 'c-',  label='Gerçek Y')
    ax3.plot(h_time, h_y_est,  'm--', label='EKF Tahmin Y')
    ax3.plot(h_time, h_y_dr,   'y:',  label='DR Y')
    ax3.set_title("3. Zaman Ekseninde Lokalizasyon X(t) ve Y(t)")
    ax3.set_xlabel("Zaman (s)"); ax3.set_ylabel("Konum (m)")
    ax3.legend(fontsize=7); ax3.grid(True)

  
    ax4 = fig.add_subplot(2, 2, 4)
    ax4.plot(h_time, h_error, 'k-', linewidth=1.5, label='Konum Hatası')
    ax4.axhline(y=rmse, color='r', linestyle='--', label=f'RMSE = {rmse:.3f} m')
    ax4.axhline(y=mae,  color='b', linestyle=':',  label=f'MAE  = {mae:.3f} m')
    ax4.set_title("4. Zaman Boyunca Konum Hatası Analizi")
    ax4.set_xlabel("Zaman (s)"); ax4.set_ylabel("Hata (m)")
    ax4.legend(); ax4.grid(True)

    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    main()
