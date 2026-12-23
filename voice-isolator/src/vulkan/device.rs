//! A Vulkan device's compute queue, its buffers and one command buffer at a
//! time. Shaders reach buffers by address, passed as push constants.

use ash::vk;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::sync::{Arc, Mutex, PoisonError};

/// How long a submission may take before the device counts as lost.
const TIMEOUT_MS: i32 = 2000;
/// Shared memory the largest shader takes; Vulkan promises only 16 KiB.
const SHARED_MEMORY: u32 = 22_528;
/// Invocations of the largest workgroup; Vulkan promises only 128.
const INVOCATIONS: u32 = 256;
/// Invocations of `matmul.comp`'s workgroup, which full subgroups must divide.
const FULL_SUBGROUP: u32 = 64;

fn failed(what: &'static str) -> impl Fn(vk::Result) -> String {
    move |e| format!("Vulkan: {what}: {e}")
}

pub struct Device {
    _entry: ash::Entry,
    instance: ash::Instance,
    physical: vk::PhysicalDevice,
    device: ash::Device,
    fence_fd: ash::khr::external_fence_fd::Device,
    family: u32,
    /// Submitting takes the queue alone.
    queue: Mutex<vk::Queue>,
    layout: vk::PipelineLayout,
    pipelines: Vec<vk::Pipeline>,
}

impl Device {
    /// Opens the fastest kind of GPU that has what the shaders need.
    pub fn open() -> Result<Self, String> {
        // SAFETY: the system's Vulkan loader, which other programs load too.
        let entry = unsafe { ash::Entry::load() }.map_err(|e| format!("no Vulkan loader: {e}"))?;
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let info = vk::InstanceCreateInfo::default().application_info(&app);
        // SAFETY: `info` and what it points to outlive the call.
        let instance = unsafe { entry.create_instance(&info, None) }
            .map_err(failed("creating an instance"))?;
        let opened = Self::choose(&instance).and_then(|(physical, family)| {
            Ok((
                physical,
                family,
                Self::connect(&instance, physical, family)?,
            ))
        });
        let (physical, family, device) = match opened {
            Ok(opened) => opened,
            Err(e) => {
                // SAFETY: nothing made from the instance is left.
                unsafe { instance.destroy_instance(None) };
                return Err(e);
            }
        };
        // SAFETY: `connect` asked for one queue of `family`.
        let queue = unsafe { device.get_device_queue(family, 0) };
        let mut this = Self {
            fence_fd: ash::khr::external_fence_fd::Device::new(&instance, &device),
            _entry: entry,
            instance,
            physical,
            device,
            family,
            queue: Mutex::new(queue),
            layout: vk::PipelineLayout::null(),
            pipelines: Vec::new(),
        };
        let push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(Push::ROOM as u32)];
        let info = vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push);
        // SAFETY: `info` and what it points to outlive the call.
        this.layout = unsafe { this.device.create_pipeline_layout(&info, None) }
            .map_err(failed("creating a pipeline layout"))?;
        Ok(this)
    }

    /// Makes a pipeline of each of `shaders`, SPIR-V, with `constant` as their
    /// specialization constant 0; those numbered in `full` get full subgroups.
    pub fn compile(
        &mut self,
        shaders: &[&[u8]],
        full: &[usize],
        constant: u32,
    ) -> Result<(), String> {
        for (i, code) in shaders.iter().enumerate() {
            let flags = if full.contains(&i) {
                vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS
            } else {
                vk::PipelineShaderStageCreateFlags::empty()
            };
            let pipeline = self.pipeline(code, flags, constant)?;
            self.pipelines.push(pipeline);
        }
        Ok(())
    }

    pub fn name(&self) -> String {
        // SAFETY: `physical` is this instance's.
        let p = unsafe { self.instance.get_physical_device_properties(self.physical) };
        p.device_name_as_c_str()
            .map_or_else(|_| "GPU".into(), |name| name.to_string_lossy().into_owned())
    }

    pub fn vendor(&self) -> u32 {
        // SAFETY: `physical` is this instance's.
        unsafe { self.instance.get_physical_device_properties(self.physical) }.vendor_id
    }

    /// Whether the GPU shares the processor's memory.
    pub fn integrated(&self) -> bool {
        // SAFETY: `physical` is this instance's.
        let p = unsafe { self.instance.get_physical_device_properties(self.physical) };
        p.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU
    }

    /// A GPU, discrete before integrated, and its compute queue family, one
    /// without graphics where there is one: work there leaves the desktop's
    /// queue be. A CPU posing as a device is far too slow.
    fn choose(instance: &ash::Instance) -> Result<(vk::PhysicalDevice, u32), String> {
        // SAFETY: a live instance.
        let devices =
            unsafe { instance.enumerate_physical_devices() }.map_err(failed("listing devices"))?;
        devices
            .into_iter()
            .filter_map(|d| {
                // SAFETY: `d` is this instance's.
                let p = unsafe { instance.get_physical_device_properties(d) };
                let rank = match p.device_type {
                    vk::PhysicalDeviceType::DISCRETE_GPU => 0,
                    vk::PhysicalDeviceType::INTEGRATED_GPU => 1,
                    vk::PhysicalDeviceType::VIRTUAL_GPU => 2,
                    _ => return None,
                };
                let fits = p.api_version >= vk::API_VERSION_1_3
                    && p.limits.max_compute_shared_memory_size >= SHARED_MEMORY
                    && p.limits.max_compute_work_group_invocations >= INVOCATIONS
                    && p.limits.max_compute_work_group_size[0] >= INVOCATIONS
                    && Self::has_features(instance, d);
                let family = Self::compute_family(instance, d)?;
                fits.then_some((rank, d, family))
            })
            .min_by_key(|&(rank, ..)| rank)
            .map(|(_, d, family)| (d, family))
            .ok_or_else(|| {
                "no GPU with Vulkan 1.3, 64-bit integers, 16-bit floats, 8-bit storage, full subgroups, buffer addresses and exportable fences"
                    .into()
            })
    }

    fn has_features(instance: &ash::Instance, d: vk::PhysicalDevice) -> bool {
        let mut v11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut v12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut v13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut all = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut v11)
            .push_next(&mut v12)
            .push_next(&mut v13);
        let mut subgroups = vk::PhysicalDeviceVulkan11Properties::default();
        let mut sizes = vk::PhysicalDeviceVulkan13Properties::default();
        let mut properties = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut subgroups)
            .push_next(&mut sizes);
        // SAFETY: `d` is this instance's, and the chains outlive the calls.
        let extensions = unsafe {
            instance.get_physical_device_properties2(d, &mut properties);
            instance.get_physical_device_features2(d, &mut all);
            instance.enumerate_device_extension_properties(d)
        };
        let fences = extensions.is_ok_and(|e| {
            e.iter()
                .any(|e| e.extension_name_as_c_str() == Ok(ash::khr::external_fence_fd::NAME))
        });
        let int64 = all.features.shader_int64 == vk::TRUE;
        fences
            && int64
            && subgroups
                .subgroup_supported_stages
                .contains(vk::ShaderStageFlags::COMPUTE)
            && subgroups
                .subgroup_supported_operations
                .contains(vk::SubgroupFeatureFlags::ARITHMETIC | vk::SubgroupFeatureFlags::QUAD)
            && sizes.min_subgroup_size >= 4
            && sizes.max_subgroup_size <= FULL_SUBGROUP
            && v11.storage_buffer16_bit_access == vk::TRUE
            && v12.storage_buffer8_bit_access == vk::TRUE
            && v12.shader_float16 == vk::TRUE
            && v12.buffer_device_address == vk::TRUE
            && v13.synchronization2 == vk::TRUE
            && v13.compute_full_subgroups == vk::TRUE
    }

    fn compute_family(instance: &ash::Instance, d: vk::PhysicalDevice) -> Option<u32> {
        // SAFETY: `d` is this instance's.
        let families = unsafe { instance.get_physical_device_queue_family_properties(d) };
        (0..)
            .zip(&families)
            .filter(|(_, f)| f.queue_flags.contains(vk::QueueFlags::COMPUTE))
            .min_by_key(|(_, f)| f.queue_flags.contains(vk::QueueFlags::GRAPHICS))
            .map(|(i, _)| i)
    }

    fn connect(
        instance: &ash::Instance,
        physical: vk::PhysicalDevice,
        family: u32,
    ) -> Result<ash::Device, String> {
        let queues = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&[1.0])];
        let extensions = [ash::khr::external_fence_fd::NAME.as_ptr()];
        let mut v11 =
            vk::PhysicalDeviceVulkan11Features::default().storage_buffer16_bit_access(true);
        let mut v12 = vk::PhysicalDeviceVulkan12Features::default()
            .storage_buffer8_bit_access(true)
            .shader_float16(true)
            .buffer_device_address(true);
        let mut v13 = vk::PhysicalDeviceVulkan13Features::default()
            .synchronization2(true)
            .compute_full_subgroups(true);
        // The shaders step their buffer addresses in 64 bits.
        let core = vk::PhysicalDeviceFeatures::default().shader_int64(true);
        let info = vk::DeviceCreateInfo::default()
            .enabled_features(&core)
            .queue_create_infos(&queues)
            .enabled_extension_names(&extensions)
            .push_next(&mut v11)
            .push_next(&mut v12)
            .push_next(&mut v13);
        // SAFETY: `choose` found the features, the extension and the family.
        unsafe { instance.create_device(physical, &info, None) }.map_err(failed("opening the GPU"))
    }

    fn pipeline(
        &self,
        code: &[u8],
        flags: vk::PipelineShaderStageCreateFlags,
        constant: u32,
    ) -> Result<vk::Pipeline, String> {
        let words = ash::util::read_spv(&mut std::io::Cursor::new(code))
            .map_err(|e| format!("a shader: {e}"))?;
        let info = vk::ShaderModuleCreateInfo::default().code(&words);
        let value = constant.to_ne_bytes();
        let entry = [vk::SpecializationMapEntry::default().size(value.len())];
        let constants = vk::SpecializationInfo::default()
            .map_entries(&entry)
            .data(&value);
        // SAFETY: `glslc` compiled `code`; the module outlives the pipeline's
        // creation, which is all that reads it.
        unsafe {
            let module = self
                .device
                .create_shader_module(&info, None)
                .map_err(failed("creating a shader"))?;
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .flags(flags)
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main")
                .specialization_info(&constants);
            let info = [vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(self.layout)];
            let made = self
                .device
                .create_compute_pipelines(vk::PipelineCache::null(), &info, None);
            self.device.destroy_shader_module(module, None);
            made.map(|p| p[0])
                .map_err(|(_, e)| failed("creating a pipeline")(e))
        }
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        // SAFETY: buffers and commands hold the device, so none is left, and
        // each waited for its work.
        unsafe {
            for &p in &self.pipelines {
                self.device.destroy_pipeline(p, None);
            }
            self.device.destroy_pipeline_layout(self.layout, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

/// Where a buffer lies.
#[derive(Clone, Copy, PartialEq)]
pub enum Place {
    Device,
    /// Mapped, for the CPU to write; reading it back is slow.
    Upload,
    /// Mapped, for the CPU to read.
    Download,
}

pub struct Buffer {
    device: Arc<Device>,
    handle: vk::Buffer,
    memory: vk::DeviceMemory,
    pub address: u64,
    mapped: *mut u8,
    size: usize,
}

// SAFETY: the mapping belongs to the buffer, and only `&mut` writes through it.
unsafe impl Send for Buffer {}
// SAFETY: as above; `&` only reads.
unsafe impl Sync for Buffer {}

impl Buffer {
    pub fn new(device: &Arc<Device>, size: usize, place: Place) -> Result<Self, String> {
        let mut this = Self {
            device: Arc::clone(device),
            handle: vk::Buffer::null(),
            memory: vk::DeviceMemory::null(),
            address: 0,
            mapped: std::ptr::null_mut(),
            size,
        };
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let wanted = match place {
            Place::Device => vk::MemoryPropertyFlags::DEVICE_LOCAL,
            Place::Upload => host,
            Place::Download => host | vk::MemoryPropertyFlags::HOST_CACHED,
        };
        let d = &device.device;
        let info = vk::BufferCreateInfo::default().size(size as u64).usage(
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST,
        );
        // SAFETY: the handles are this device's, and the memory is of a type
        // the buffer takes and as large as it needs.
        unsafe {
            this.handle = d
                .create_buffer(&info, None)
                .map_err(failed("creating a buffer"))?;
            let needs = d.get_buffer_memory_requirements(this.handle);
            let index = (0..)
                .zip(
                    device
                        .instance
                        .get_physical_device_memory_properties(device.physical)
                        .memory_types_as_slice(),
                )
                .find(|(i, t)| {
                    needs.memory_type_bits & 1 << i != 0 && t.property_flags.contains(wanted)
                })
                .map(|(i, _)| i)
                .ok_or("Vulkan: the GPU has no memory of a kind the engine needs")?;
            let mut flags = vk::MemoryAllocateFlagsInfo::default()
                .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let info = vk::MemoryAllocateInfo::default()
                .allocation_size(needs.size)
                .memory_type_index(index)
                .push_next(&mut flags);
            this.memory = d
                .allocate_memory(&info, None)
                .map_err(failed("allocating memory"))?;
            d.bind_buffer_memory(this.handle, this.memory, 0)
                .map_err(failed("binding memory"))?;
            if place != Place::Device {
                this.mapped = d
                    .map_memory(this.memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
                    .map_err(failed("mapping memory"))?
                    .cast();
            }
            this.address = d.get_buffer_device_address(
                &vk::BufferDeviceAddressInfo::default().buffer(this.handle),
            );
        }
        Ok(this)
    }

    /// Copies `values` to byte `at` of a mapped buffer, for the commands
    /// submitted next.
    pub fn write<T: Copy>(&mut self, at: usize, values: &[T]) {
        let bytes = size_of_val(values);
        assert!(!self.mapped.is_null() && at + bytes <= self.size);
        // SAFETY: the bytes lie in the mapping, and no work runs between
        // `Commands::submit`'s success, or `Commands::idle`'s, and the next submission.
        unsafe {
            std::ptr::copy_nonoverlapping(values.as_ptr().cast(), self.mapped.add(at), bytes);
        }
    }

    /// The first `n` halves of a mapped buffer, as the last submission left
    /// them.
    pub fn halves(&self, n: usize) -> &[u16] {
        assert!(!self.mapped.is_null() && n * size_of::<u16>() <= self.size);
        // SAFETY: as in `write`; mappings are aligned to 64 bytes at least.
        unsafe { std::slice::from_raw_parts(self.mapped.cast(), n) }
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        // SAFETY: the buffer's own handles, and `Commands` waited for the work
        // that used them.
        unsafe {
            self.device.device.destroy_buffer(self.handle, None);
            self.device.device.free_memory(self.memory, None);
        }
    }
}

/// A pass's push constants: its addresses, then its numbers.
pub struct Push {
    bytes: [u8; Self::ROOM],
    len: usize,
}

impl Push {
    /// What every device takes.
    const ROOM: usize = 128;

    pub fn new(addresses: &[u64], numbers: &[usize]) -> Self {
        let mut p = Self {
            bytes: [0; Self::ROOM],
            len: 0,
        };
        for a in addresses {
            p.bytes[p.len..p.len + 8].copy_from_slice(&a.to_le_bytes());
            p.len += 8;
        }
        for &n in numbers {
            p.bytes[p.len..p.len + 4].copy_from_slice(&(n as u32).to_le_bytes());
            p.len += 4;
        }
        p
    }
}

/// A command buffer, recorded and waited for call after call.
pub struct Commands {
    device: Arc<Device>,
    pool: vk::CommandPool,
    /// Each one's commands, and whether they are recorded. They are recorded once:
    /// an NVIDIA driver puts shaders a hundred times slower, for a few calls, into
    /// commands recorded anew each call.
    programs: Vec<(vk::CommandBuffer, bool)>,
    /// The number of the one being recorded, and its commands.
    open: usize,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    /// Signaled once the work a timed out `submit` left is done.
    late: Option<OwnedFd>,
}

impl Commands {
    /// Room for `programs` recordings, which `submit` takes by their numbers.
    pub fn new(device: &Arc<Device>, programs: usize) -> Result<Self, String> {
        let mut this = Self {
            device: Arc::clone(device),
            pool: vk::CommandPool::null(),
            programs: Vec::new(),
            open: 0,
            cmd: vk::CommandBuffer::null(),
            fence: vk::Fence::null(),
            late: None,
        };
        let d = &device.device;
        let info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(device.family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let mut export = vk::ExportFenceCreateInfo::default()
            .handle_types(vk::ExternalFenceHandleTypeFlags::SYNC_FD);
        // SAFETY: the handles are this device's, and the infos outlive the
        // calls.
        unsafe {
            this.pool = d
                .create_command_pool(&info, None)
                .map_err(failed("creating a command pool"))?;
            let info = vk::CommandBufferAllocateInfo::default()
                .command_pool(this.pool)
                .command_buffer_count(programs as u32);
            this.programs = d
                .allocate_command_buffers(&info)
                .map_err(failed("allocating command buffers"))?
                .into_iter()
                .map(|cmd| (cmd, false))
                .collect();
            this.fence = d
                .create_fence(&vk::FenceCreateInfo::default().push_next(&mut export), None)
                .map_err(failed("creating a fence"))?;
        }
        Ok(this)
    }

    /// Whether program `number` is still to be recorded, by what follows up to
    /// [`Self::end`].
    pub fn begin(&mut self, number: usize) -> Result<bool, String> {
        let (cmd, recorded) = self.programs[number];
        if recorded {
            return Ok(false);
        }
        (self.open, self.cmd) = (number, cmd);
        let info = vk::CommandBufferBeginInfo::default();
        // SAFETY: a program is submitted only once recorded, so this one is not
        // at work.
        unsafe { self.device.device.begin_command_buffer(cmd, &info) }
            .map_err(failed("recording"))?;
        Ok(true)
    }

    pub fn end(&mut self) -> Result<(), String> {
        // SAFETY: recording, by `begin`.
        unsafe { self.device.device.end_command_buffer(self.cmd) }.map_err(failed("recording"))?;
        self.programs[self.open].1 = true;
        Ok(())
    }

    /// Copies `size` bytes from `at` in `from` to `into` in `to`.
    pub fn copy(&self, from: &Buffer, at: u64, to: &Buffer, into: u64, size: usize) {
        assert!(at as usize + size <= from.size && into as usize + size <= to.size);
        let region = [vk::BufferCopy::default()
            .src_offset(at)
            .dst_offset(into)
            .size(size as u64)];
        // SAFETY: both ranges lie in their buffers, which outlive the work.
        unsafe {
            self.device
                .device
                .cmd_copy_buffer(self.cmd, from.handle, to.handle, &region);
        }
    }

    pub fn clear(&self, buffer: &Buffer) {
        // SAFETY: a whole buffer, which outlives the work.
        unsafe {
            self.device
                .device
                .cmd_fill_buffer(self.cmd, buffer.handle, 0, vk::WHOLE_SIZE, 0);
        }
    }

    /// What was recorded is written before anything after reads or writes.
    pub fn barrier(&self) {
        let work = vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::TRANSFER;
        let barrier = [vk::MemoryBarrier2::default()
            .src_stage_mask(work)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(work | vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
        let info = vk::DependencyInfo::default().memory_barriers(&barrier);
        // SAFETY: recording, by `begin`.
        unsafe { self.device.device.cmd_pipeline_barrier2(self.cmd, &info) };
    }

    /// Runs `groups` workgroups of the device's shader number `shader`.
    ///
    /// # Safety
    /// `push` must hold the shader's block, its addresses room for every
    /// element `groups` reach, in buffers that outlive the work.
    pub unsafe fn dispatch(&self, shader: usize, push: &Push, groups: [usize; 3]) {
        let d = &self.device.device;
        let [x, y, z] = groups.map(|g| g as u32);
        // SAFETY: recording, by `begin`; the rest is the caller's.
        unsafe {
            let pipeline = self.device.pipelines[shader];
            d.cmd_bind_pipeline(self.cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
            d.cmd_push_constants(
                self.cmd,
                self.device.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                &push.bytes[..push.len],
            );
            d.cmd_dispatch(self.cmd, x, y, z);
        }
    }

    /// Refuses while the GPU still runs a submission that timed out. The mapped
    /// buffers of these commands are the CPU's only past this check.
    pub fn idle(&mut self) -> Result<(), String> {
        if let Some(fd) = &self.late {
            wait(fd, 0)?;
            self.late = None;
        }
        Ok(())
    }

    /// Runs what was recorded and sleeps until it is done: `vkWaitForFences`
    /// spins in NVIDIA's driver, `poll` does not.
    pub fn submit<const N: usize>(&mut self, programs: [usize; N]) -> Result<(), String> {
        self.idle()?;
        let d = &self.device.device;
        let commands = programs.map(|n| {
            let (cmd, recorded) = self.programs[n];
            assert!(recorded);
            vk::CommandBufferSubmitInfo::default().command_buffer(cmd)
        });
        let submit = [vk::SubmitInfo2::default().command_buffer_infos(&commands)];
        // Exporting the fence as a descriptor resets it.
        let export = vk::FenceGetFdInfoKHR::default()
            .fence(self.fence)
            .handle_type(vk::ExternalFenceHandleTypeFlags::SYNC_FD);
        // SAFETY: the queue is locked while it takes the work, whose buffers
        // outlive it, and the fence is unsignaled.
        let fd = unsafe {
            {
                let queue = self
                    .device
                    .queue
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                d.queue_submit2(*queue, &submit, self.fence)
                    .map_err(failed("submitting"))?;
            }
            match self.device.fence_fd.get_fence_fd(&export) {
                Ok(fd) => fd,
                Err(e) => {
                    // Without a descriptor nothing else tells when the work ends.
                    let _ = d.wait_for_fences(&[self.fence], true, u64::MAX);
                    let _ = d.reset_fences(&[self.fence]);
                    return Err(failed("exporting a fence")(e));
                }
            }
        };
        // -1 stands for a fence signaled already.
        if fd < 0 {
            return Ok(());
        }
        // SAFETY: the export gave this descriptor to the caller.
        let fd = unsafe { OwnedFd::from_raw_fd(fd) };
        if let Err(e) = wait(&fd, TIMEOUT_MS) {
            self.late = Some(fd);
            return Err(e);
        }
        succeeded(&fd)
    }
}

/// Sleeps until `fence` is signaled, `timeout` ms at most unless it is negative.
fn wait(fence: &OwnedFd, timeout: i32) -> Result<(), String> {
    let mut wait = libc::pollfd {
        fd: fence.as_raw_fd(),
        events: libc::POLLIN,
        revents: 0,
    };
    loop {
        // SAFETY: one live `pollfd`.
        match unsafe { libc::poll(&raw mut wait, 1, timeout) } {
            0 => return Err("Vulkan: the GPU did not answer in time".into()),
            n if n > 0 => return Ok(()),
            _ => {
                let e = std::io::Error::last_os_error();
                if e.kind() != std::io::ErrorKind::Interrupted {
                    return Err(format!("Vulkan: waiting for the GPU: {e}"));
                }
            }
        }
    }
}

/// Whether the work behind a signaled `fence` ran: a GPU reset signals it too, and
/// `poll` does not tell the two apart.
fn succeeded(fence: &OwnedFd) -> Result<(), String> {
    /// `struct sync_file_info` of `linux/sync_file.h`.
    #[repr(C)]
    struct Info {
        name: [u8; 32],
        status: i32,
        flags: u32,
        num_fences: u32,
        pad: u32,
        fences: u64,
    }
    // SAFETY: a plain value; all zeroes asks for the status alone.
    let mut info: Info = unsafe { std::mem::zeroed() };
    let request = libc::_IOWR::<Info>(u32::from(b'>'), 4);
    // SAFETY: SYNC_IOC_FILE_INFO reads and writes one live `Info`.
    if unsafe { libc::ioctl(fence.as_raw_fd(), request, &raw mut info) } != 0 {
        let e = std::io::Error::last_os_error();
        return Err(format!("Vulkan: reading a fence: {e}"));
    }
    if info.status < 0 {
        let e = std::io::Error::from_raw_os_error(-info.status);
        return Err(format!("Vulkan: the GPU gave up the work: {e}"));
    }
    Ok(())
}

impl Drop for Commands {
    fn drop(&mut self) {
        // Without a limit: the work still uses the handles and the buffers. A lost
        // device signals it too.
        if let Some(fd) = &self.late {
            let _ = wait(fd, -1);
        }
        // SAFETY: the handles are this value's own, and no work uses them: `submit`
        // waited for all but the late one.
        unsafe {
            let d = &self.device.device;
            d.destroy_fence(self.fence, None);
            d.destroy_command_pool(self.pool, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn device() -> Option<Arc<Device>> {
        Device::open()
            .inspect_err(|e| eprintln!("skipped a GPU test: {e}"))
            .ok()
            .map(Arc::new)
    }

    /// Guards: memory: what a safe call would do past a buffer's end, or with
    /// commands never recorded.
    #[test]
    fn out_of_bounds_refused() {
        let Some(device) = device() else { return };
        let mut upload = Buffer::new(&device, 16, Place::Upload).unwrap();
        let mut inside = Buffer::new(&device, 16, Place::Device).unwrap();
        let mut commands = Commands::new(&device, 1).unwrap();
        let refused = |what: &str, call: &mut dyn FnMut()| {
            let panicked = plugin_guard::no_unwind(true, || {
                call();
                false
            });
            assert!(panicked, "{what}");
        };
        refused("write past the end", &mut || upload.write(12, &[0u32; 2]));
        refused("write unmapped", &mut || inside.write(0, &[0u32]));
        refused("read past the end", &mut || _ = upload.halves(9));
        refused("read unmapped", &mut || _ = inside.halves(1));
        refused("copy from past the end", &mut || {
            commands.copy(&upload, 8, &inside, 0, 16)
        });
        refused("copy to past the end", &mut || {
            commands.copy(&upload, 0, &inside, 8, 16)
        });
        refused("submit unrecorded", &mut || _ = commands.submit([0]));
    }

    /// Guards: memory: the GPU may still read and write the mapped buffers.
    #[test]
    fn late_work_holds_the_buffers() {
        let Some(device) = device() else { return };
        let mut commands = Commands::new(&device, 1).unwrap();
        // A pipe stands for the fence: readable once its writer is gone.
        let (fence, work) = std::io::pipe().unwrap();
        commands.late = Some(fence.into());
        assert!(commands.idle().is_err());
        assert!(commands.submit([]).is_err());
        drop(work);
        assert!(commands.idle().is_ok());
        assert!(commands.late.is_none());
    }
}
