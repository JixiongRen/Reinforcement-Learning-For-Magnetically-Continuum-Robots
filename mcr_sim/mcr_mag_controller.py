import Sofa
import numpy as np
from splib.numerics import Quat, Vec3
from scipy.spatial.transform import Rotation as R


class MagController(Sofa.Core.Controller):
    """
    A class that takes the desired magnetic field inputs and calculates the
    torque applied on the magnets of the magnetic instrument. The torques are
    applied to the SOFA mechanical model at every time step.

    :param e_mns: The object defining the eMNS
    :param instrument: The object defining the instrument
    :param T_sim_mns: The transform defining the pose of the sofa_sim frame center in Navion frame [x, y, z, qx, qy, qz, qw]
    :type T_sim_mns: list[float]
    :param field_des: The desired magnetic field (m)
    :type field_des: float
    :param `*args`: The variable arguments are passed to the SofaCoreController
    :param `**kwargs`: The keyword arguments arguments are passed to the SofaCoreController
    """

    def __init__(self, e_mns, instrument, T_sim_mns, field_des=np.array([0.0, 0.0, 0.0]), *args, **kwargs):

        # These are needed (and the normal way to override from a python class)
        Sofa.Core.Controller.__init__(self, *args, **kwargs)

        self.e_mns = e_mns
        self.instrument = instrument
        self.T_sim_mns = T_sim_mns
        self.field_des = field_des

        # 所有磁体共用同一个磁力矩（假设它们是相同的材料）
        self.magnet_moment = instrument.magnets[0].dipole_moment
        self.BG = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        # 初始化时获取磁体数量
        self.num_nodes = len(self.instrument.MO.position)
        self.num_magnets = len(self.instrument.index_mag)

        # Position of the entry point
        self.initPos = np.array([self.T_sim_mns[0], self.T_sim_mns[1], self.T_sim_mns[2]])

    def onAnimateBeginEvent(self, event):
        """
        Apply the torque on the magnetic nodes given a desired field and
        the pose of the nodes.
        计算并施加磁场力矩到导管上的每一个磁体节点
        """

        self.num_nodes = len(self.instrument.MO.position)
        # 获取最新的磁体数量
        self.num_magnets = len(self.instrument.index_mag)

        magnetic_field = None  # 用于存储最后一个计算的磁场，供可视化使用

        # 遍历所有磁体
        for i in range(self.num_magnets):
            # 获取磁体在柔性段中的索引
            magnet_index = self.instrument.index_mag[i]

            # 计算在MO.position数组中的实际索引位置
            # 柔性段在导管的尾部，所以从数组末尾向前推算
            actual_index = self.num_nodes - self.instrument.num_elem_tip + magnet_index

            # 确保索引有效
            if actual_index >= 0 and actual_index < self.num_nodes:
                pos = self.instrument.MO.position[actual_index]
                quat = Quat(pos[3], pos[4], pos[5], pos[6])

                # 更新磁体在Navion坐标系中的位置
                actualPos = np.array([pos[0], pos[1], pos[2]]) + np.array([self.T_sim_mns[0], self.T_sim_mns[1], self.T_sim_mns[2]])  # pose of the tip in Navion frame

                # 计算需要的电流来产生所需磁场
                currents = self.e_mns.field_to_currents(field=self.field_des, position=actualPos)
                # 根据电流计算实际磁场
                field = self.e_mns.currents_to_field(currents=currents, position=actualPos)

                self.BG = field

                # 计算磁力矩
                B = Vec3(self.BG[0] * self.magnet_moment, self.BG[1] * self.magnet_moment, self.BG[2] * self.magnet_moment)
                magnetic_field = B

                # 计算磁体上的扭矩
                r = R.from_quat(quat)
                X = r.apply([1.0, 0.0, 0.0])
                T = Vec3()
                T = T.cross(X, magnetic_field)

                # 更新力和扭矩
                # 注意：实际磁体索引在模型中的位置
                force_index = magnet_index
                if force_index < len(self.instrument.CFF.forces):
                    self.instrument.CFF.forces[force_index][:] = [0, 0, 0, T[0], T[1], T[2]]

        # 可视化最后一个计算的磁场（在SOFA GUI中）
        if magnetic_field is not None:
            self.instrument.CFF_visu.force = [magnetic_field[0], magnetic_field[1], magnetic_field[2], 0, 0, 0]
